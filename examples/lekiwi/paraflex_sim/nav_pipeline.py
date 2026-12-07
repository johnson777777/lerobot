"""The full navigation pipeline of the paired arena, cameras only (no MuJoCo segmentation, no true poses):

    1. drive to the target's container (OWLv2 + SAM2 on the front camera, silhouette fit, wall-foot heading), stop at
       its stand-off facing the wall;
    2. drive along the wall beside it until a small object is seen in the search zone (OWLv2 objectness, SAM2 mask,
       floor size of the class), approach it with its middle aimed at the middle of the grasp region, straight in on
       odometry;
    3. with --wrist only (off until the real wrist camera is calibrated, see the README): unfold the arm to rest and
       centre the object with the wrist camera (a fixed camera over the floor in that pose): move the base by the
       measured offset until the object's middle is at the middle of the grasp region.

    python examples/lekiwi/paraflex_sim/nav_pipeline.py --targets m5x40_screw_a marker_red phillips_screwdriver \
        --episodes 10 --odo-error 0.03 --output outputs/nav_box/pipeline/run.json

The detector runs every --period control steps (30 Hz) and its result is applied --latency steps after the image was
taken (vision.Track carries it on odometry in between); --drop / --false-box inject detector faults. The layout is
arena.py's paired layout (configs/arena_final.yaml pairing, one container per wall, no foreign object in a search
zone): any small object beside the container belongs to the target's category, as in the real tasks of
jjjff/lekiwi-all ("Grab the screw", "Pick up the tool", "Grasp the marker"). Success as nav_object.py (judge, class
level): the grasp point of an object of the category inside the region of the real grasps, no robot contact.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import math
import time
from collections import deque
from pathlib import Path

import cv2
import mujoco
import numpy as np
from arena import TARGETS, footprints, pairing, sample_arena_layout
from nav_box import FPS, TRAVEL_POSE, Controller, FrontCamera, rel_pose
from nav_object import (
    EpisodeIO,
    OracleEstimator,
    Segmenter,
    WallSearch,
    _heights,
    class_size,
    judge,
    object_centre,
)
from paraflex_env import GRIPPER_KEY, ParaFlexLeKiwiSim
from vision import (
    CONTAINER_PROMPTS,
    SMALL_PROMPTS,
    Faults,
    OwlSam,
    Track,
    WristCamera,
    container_box,
    floor_contact,
    mask_floor_stats,
    near_small_boxes,
    rotate_camera,
    small_boxes,
    upright_turns,
)

# --look-pose: the rest pose with the wrist flexed up, rolled 20 deg and the gripper open (the jaws then hide less of
# the floor ahead): the wrist camera looks ahead and down from 25 cm at 45 deg; the fin tips reach into the top of
# the front image (3 %). Past its own jaws (29 % of its image) it sees the floor 0.45 m ahead of the base origin from
# 0.21 m left to 0.27 m right, and everything from 0.55 m on (wrist_flex 20 deg: from 0.55 m only)
LOOK_POSE = (-4.7, -103.8, 96.4, 30.0, -11.2)
LOOK_GRIPPER = 100.0  # %, open

CONFIG = "arena_final.yaml"


class ContactEstimator(OracleEstimator):
    """OracleEstimator with the position of an object to be grasped from the floor contact of its mask
    (vision.floor_contact), the depth of its class footprint."""

    def point(self, mask: np.ndarray) -> tuple[float, float] | None:
        return floor_contact(self.cam, mask, self.size[1] / 2)


def region_centre(oid: str) -> np.ndarray:
    """Middle of the target's success region (forward, right): where stage 3 puts the object's middle. The grasp
    point lies a few cm along the object from its middle, either way (the detector cannot tell the ends apart)."""
    reg = TARGETS[oid]["region"]
    return np.array([sum(reg["forward"]) / 2, sum(reg["right"]) / 2])


def group_sizes(sim, members: list[str]) -> tuple[float, float, float]:
    """Floor length limits of a small object of the group (min, max of the long side) and its mean height."""
    s = np.array([class_size(sim, o) for o in members])
    return float(s[:, 0].min()), float(s[:, 0].max()), float(s[:, 2].mean())


class Perception:
    """The detector calls of one episode, with faults, logging and the frames of the video."""

    def __init__(self, owl: OwlSam, faults: Faults, video: Path | None):
        self.owl, self.faults, self.video = owl, faults, video
        self.writer = None
        self.calls = 0
        self.ms: list[float] = []
        # for the overview video: boxes, mask, text of the last detector call, and its camera's image now
        self.last: tuple = ([], None, "")
        self.view = lambda: None

    def detect(self, rgb: np.ndarray) -> dict:
        t = time.time()
        det = self.faults(self.owl.detect(rgb), *rgb.shape[:2])
        self.ms.append(1000 * (time.time() - t))
        self.calls += 1
        return det

    def frame(self, rgb: np.ndarray, boxes, mask, text: str) -> None:
        self.last = (boxes, mask, text)
        if self.video is None:
            return
        img = draw_detection(rgb, boxes, mask, text)
        if self.writer is None:
            self.video.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (640, 480))
        self.writer.write(cv2.cvtColor(fit_640x480(img), cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def fit_640x480(img: np.ndarray) -> np.ndarray:
    """The image scaled into 640 x 480, black bars where the aspect differs (the upright wrist image is 480 x 640)."""
    s = min(640 / img.shape[1], 480 / img.shape[0])
    im = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))
    out = np.zeros((480, 640, 3), np.uint8)
    y, x = (480 - im.shape[0]) // 2, (640 - im.shape[1]) // 2
    out[y : y + im.shape[0], x : x + im.shape[1]] = im
    return out


def draw_detection(rgb: np.ndarray, boxes, mask, text: str) -> np.ndarray:
    """The front image with the detector's boxes (yellow) and the target's mask (magenta)."""
    img = np.ascontiguousarray(rgb.copy())
    for b in boxes:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 0), 1)
    if mask is not None:
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 0, 255), 2)
    cv2.putText(img, text, (8, 470), 0, 0.5, (255, 255, 0), 1)
    return img


class OverviewVideo:
    """Real-time video of an episode (--video-overview): the front image, the wrist image (upright in --look-pose)
    and the overview camera side by side, the last detector call drawn on the image of its camera. Every `every`-th
    control step."""

    def __init__(self, sim, per: Perception, path: Path, oid: str, every: int = 2):
        self.sim, self.per, self.path, self.oid, self.every = sim, per, path, oid, every
        self.wrist = lambda: sim.render("wrist")  # the wrist image as the pipeline sees it
        self.writer = None
        self.n = 0

    def __call__(self, label: str) -> None:
        self.n += 1
        if self.n % self.every:
            return
        boxes, mask, text = self.per.last
        on_wrist = self.per.view() is not None  # the last detector call was on the wrist camera
        front, wrist = self.sim.render("front"), self.wrist()
        if on_wrist:
            wrist = draw_detection(wrist, boxes, mask, text)
        else:
            front = draw_detection(front, boxes, mask, text)
        front, wrist = fit_640x480(front), fit_640x480(wrist)
        cv2.putText(front, f"FRONT  {label}  t={self.n / FPS:4.1f}s", (8, 22), 0, 0.6, (255, 255, 255), 2)
        cv2.putText(wrist, "WRIST", (8, 22), 0, 0.6, (255, 255, 255), 2)
        top = self.sim.render("overview")
        top = cv2.resize(top, (round(480 * top.shape[1] / top.shape[0]), 480))
        cv2.putText(top, f"target: {self.oid}", (8, 22), 0, 0.6, (255, 255, 255), 2)
        img = np.hstack([front, wrist, top])
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(self.path), fourcc, FPS / self.every, (img.shape[1], img.shape[0])
            )
        self.writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def valid_mask(det: dict, robot: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    """Pixels for the wall-foot line: not the robot, not inside any box of an object (objectness >= 0.1, boxes up to
    30% of the image), not the given mask."""
    h, w = robot.shape
    bad = robot.copy()
    for b, o in zip(det["boxes"], det["obj"], strict=True):
        if o >= 0.1 and (b[2] - b[0]) * (b[3] - b[1]) < 0.3 * h * w:
            bad[int(b[1]) : int(b[3]) + 1, int(b[0]) : int(b[2]) + 1] = True
    if extra is not None:
        bad |= cv2.dilate(extra.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return ~bad


def truth_nearest(sim, oid: str, fwd: float, right: float) -> tuple[str, float, float]:
    """The object of the target's category whose middle is nearest a robot-frame point: id, forward, right."""
    cat = TARGETS[oid]["category"]
    best = None
    for o in TARGETS:
        if TARGETS[o]["category"] != cat or o not in sim._arena_fps:
            continue
        f, r, _ = rel_pose(sim.base_pose, object_centre(sim, o), 0.0)
        d = math.hypot(f - fwd, r - right)
        if best is None or d < best[0]:
            best = (d, o, f, r)
    return best[1], best[2], best[3]


def move_base(
    io: EpisodeIO, d_fwd: float, d_right: float, odo_error: float, label: str, max_s: float = 4.0
) -> None:
    """Translate the base by (forward, right) m on odometry, heading held; then let it settle."""
    p = np.zeros(3)  # forward, left, yaw deg
    goal = np.array([d_fwd, -d_right])
    for _ in range(round(max_s * FPS)):
        err = goal - p[:2]
        if np.linalg.norm(err) < 0.002:
            break
        v = 2.0 * err
        n = np.linalg.norm(v)
        v = v * (0.06 / n) if n > 0.06 else (v * (0.015 / n) if n < 0.015 else v)
        io.tick({"x.vel": float(v[0]), "y.vel": float(v[1]), "theta.vel": float(-2.0 * p[2])}, label)
        o = io.odometry(odo_error)
        a = math.radians(p[2])
        p += [
            (math.cos(a) * o[0] - math.sin(a) * o[1]) / FPS,
            (math.sin(a) * o[0] + math.cos(a) * o[1]) / FPS,
            o[2] / FPS,
        ]
    for _ in range(round(0.4 * FPS)):
        io.tick({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, label)


def run_pipeline(
    sim, cam, owl: OwlSam, layout: dict, oid: str, container: str, a, video: Path | None, seed: int = 0
) -> dict:
    t0 = time.time()
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    rest = sim.state_vector()[:5].copy()
    wcam = WristCamera(sim)
    if a.wrist_fovy_model:  # calibration error: the model's lens, not the rendered one
        wcam.f = (wcam.h / 2) / math.tan(math.radians(a.wrist_fovy_model) / 2)
    if not hasattr(sim, "_segmenter"):
        sim._segmenter = Segmenter(sim)
    seg = sim._segmenter
    if not hasattr(sim, "_wrist_self"):  # the robot in the wrist image at rest: a fixed image region
        ws = sim.segment("wrist")
        robot_geoms = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] in sim._robot_bodies]
        m = (ws[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ws[..., 0], robot_geoms)
        m |= ws[..., 1] == int(mujoco.mjtObj.mjOBJ_SKIN)  # the fins
        sim._wrist_self = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    spec, cspec = TARGETS[oid], TARGETS[container]
    pair = pairing(sim.cfg)
    lo_len, hi_len, h_obj = group_sizes(sim, pair["groups"][container])
    cidx = owl.index(CONTAINER_PROMPTS[container])
    oidx = [owl.index(ps) for c, ps in CONTAINER_PROMPTS.items() if c != container]
    sidx = owl.index(SMALL_PROMPTS)
    faults = Faults(a.drop, a.false_box, seed=seed)
    per = Perception(owl, faults, video)
    io = EpisodeIO(sim, cam, oid, render=False)
    overview = None
    if a.video_overview and video is not None:
        overview = OverviewVideo(sim, per, video.with_name(video.stem + "_overview.mp4"), oid)
        step_only = io.tick

        def tick_and_record(cmd: dict, label: str) -> None:
            step_only(cmd, label)
            overview(label)

        io.tick = tick_and_record
    travel = np.array(LOOK_POSE if a.look_pose else TRAVEL_POSE)
    rest_grip = float(sim.state_vector()[5])
    if a.look_pose:
        io.tick({GRIPPER_KEY: LOOK_GRIPPER, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, "OPEN")
    io.arm_ramp(rest, travel, "FOLD")
    robot_px = (
        seg() == Segmenter.ROBOT
    )  # the robot in the front image at the travel pose: a fixed image region
    look = None
    if a.look_pose:
        # the wrist camera as a fixed camera of the base, calibrated once at the commanded pose (here: the sim's
        # pose after the fold), its image turned upright; the jaws: a fixed image region
        turns = upright_turns(WristCamera(sim))
        ws = sim.segment("wrist")
        robot_geoms = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] in sim._robot_bodies]
        jaw = (ws[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ws[..., 0], robot_geoms)
        jaw |= ws[..., 1] == int(mujoco.mjtObj.mjOBJ_SKIN)
        jaw = cv2.dilate(jaw.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        look = {
            "cam": rotate_camera(WristCamera(sim), turns),
            "turns": turns,
            "px": np.ascontiguousarray(np.rot90(jaw, turns)),
            "joint_err": [0.0] * 5,
        }
        if a.look_joint_err:  # each return to the pose misses it: per joint N(0, sigma), within 2 sigma
            rng = np.random.default_rng(seed + 7)
            err = np.clip(rng.normal(0.0, a.look_joint_err, 5), -2 * a.look_joint_err, 2 * a.look_joint_err)
            io.arm_ramp(travel, travel + err, "LOOK")
            travel = travel + err
            look["joint_err"] = np.round(err, 2).tolist()
    track = Track(lost_s=a.lost_s)
    pending: list[tuple[int, dict, np.ndarray]] = []
    n_max = round(a.max_seconds * FPS)
    steps0 = io.steps
    last_th = [0.0]

    def wrist_view() -> np.ndarray:
        return np.ascontiguousarray(np.rot90(sim.render("wrist"), look["turns"]))

    if overview is not None and look is not None:
        overview.wrist = wrist_view

    def capture(estimate_fn, label: str, wrist: bool = False) -> dict | None:
        """Render, detect, estimate; queue the estimate for `latency` steps later. Returns the estimate."""
        rgb = wrist_view() if wrist else sim.render("front")
        per.view = wrist_view if wrist else (lambda: None)
        det = per.detect(rgb)
        dth = math.degrees(track.pose[2] - last_th[0])
        last_th[0] = track.pose[2]
        est, boxes, mask = estimate_fn(rgb, det, dth)
        per.frame(rgb, boxes, mask, f"{label} t={(io.steps - steps0) / FPS:4.1f}s" + (" LOCK" if est else ""))
        if est is not None:
            pending.append((io.steps + a.latency, est, track.pose.copy()))
        return est

    def advance(cmd: dict, label: str) -> np.ndarray:
        io.tick(cmd, label)
        odo = io.odometry(a.odo_error)
        track.step(odo)
        for item in [p for p in pending if p[0] <= io.steps]:
            track.update(item[1], item[2])
            pending.remove(item)
        return odo

    # ------------------------------------------------------------------ stage 1: the container
    est1 = OracleEstimator(cam, None, container, class_size(sim, container), robot_px)
    last_box = [None]

    def container_estimate(rgb, det, dth):
        cb = container_box(det, cidx, a.container_threshold, last_box[0], oidx)
        if cb is None:
            est1.yaw_gate.turn(dth)
            return None, [], None
        last_box[0] = cb[0]
        mask = owl.masks(rgb, cb[0][None])[0]
        est = est1.from_mask(rgb, mask, valid_mask(det, robot_px, mask), dth)
        return est, [cb[0]], mask

    ctrl = Controller(
        alpha=0.4, stable_frames=a.period + 2, goal_forward=cspec["standoff"], standoff=cspec["standoff"]
    )
    odo = np.zeros(3)
    while io.steps - steps0 < n_max and ctrl.phase != "DONE":
        if (io.steps - steps0) % a.period == 0 and ctrl.phase not in ("FINAL", "DONE"):
            capture(container_estimate, f"1:{container}")
        odo = advance(
            ctrl(track.get() if ctrl.phase not in ("FINAL", "DONE") else None, odo), f"1:{ctrl.phase}"
        )
    stage1 = {"done": ctrl.phase == "DONE", "time_s": round((io.steps - steps0) / FPS, 2)}
    j1 = judge(
        sim, cam, layout, container
    )  # the stop of stage 1 is the stand-off: container ahead at `standoff`
    stage1["final"] = {k: round(float(j1[k]), 4) for k in ("forward", "right", "yaw_deg")}

    # ------------------------------------------------------------------ stage 2: the small object beside it
    search = WallSearch(a.room, speed=a.search_speed, dwell_s=a.dwell)
    cam2, px2 = (look["cam"], look["px"]) if look else (cam, robot_px)  # stage 2's camera
    est2 = ContactEstimator(cam2, None, oid, class_size(sim, oid), px2, gate=search.gate)
    track = Track(lost_s=a.lost_s)
    pending.clear()
    first_seen, lock_err = None, None
    box_cap = {"calls": 0, "over_cap": 0, "changed": 0}  # did the gate before the cap change what SAM2 gets?

    def object_estimate(rgb, det, dth):
        cb = container_box(det, cidx, a.container_threshold, other_idx=oidx)
        excl = [cb[0]] if cb is not None else []
        ks, every = near_small_boxes(
            det, sidx, a.obj_threshold, a.prompt_threshold, excl, cam2, search.gate, size=(cam2.w, cam2.h)
        )
        box_cap["calls"] += 1
        box_cap["over_cap"] += len(every) > 6
        box_cap["changed"] += ks != every[:6]
        if not ks:
            est2.yaw_gate.turn(dth)
            return None, [], None
        masks = owl.masks(rgb, det["boxes"][ks])
        cands = []
        for k, m in zip(ks, masks, strict=True):
            m = m & ~px2
            st = mask_floor_stats(cam2, m, h_obj / 2)
            if st is None or not search.gate(*st["middle"]):
                continue
            if look and st["middle"][1] < spec["standoff"] - 0.10:
                # nearer than the stand-off, where the target never is before the blind leg: in the wrist image
                # that is the floor between the open jaws, where the arm's own shadow lies (OWLv2 boxed it)
                continue
            # the length along the wall (the robot faces it; the objects lie along it +-15 deg). The forward extent
            # is no measure: at the grazing view a few pixels of height span centimetres of floor (a marker's cap)
            length = st["extent"][0]
            if not (0.5 * lo_len <= length <= 1.5 * hi_len + 0.03):
                continue
            cands.append((st, m, det["boxes"][k]))
        if not cands:
            est2.yaw_gate.turn(dth)
            return None, [det["boxes"][k] for k in ks], None
        cur = track.get()
        ref = np.array([cur["right"], cur["forward"]]) if cur is not None else np.zeros(2)
        st, m, b = min(cands, key=lambda c: np.linalg.norm(c[0]["middle"] - ref))
        est = est2.from_mask(rgb, m, valid_mask(det, px2, m), dth)
        return est, [c[2] for c in cands], m

    # stages 2 and 3 put the object's middle on the middle of the success region: its grasp point lies a few cm
    # from the middle along the object, either way (the tool's region spans right -10.6..4.3 cm, so a screwdriver's
    # middle straight ahead put the grasp point at +4.4 cm, out, in half the episodes without stage 3)
    goal = region_centre(oid)
    ctrl2 = Controller(alpha=0.4, stable_frames=a.period + 2, goal_forward=goal[0], standoff=spec["standoff"])
    searching, waited, at_final, revisited = True, 0, None, False
    recent: deque[bool] = deque(maxlen=4)  # the last detector calls: a lock is 2 of them with the object
    sightings: list[tuple[float, float]] = []  # search start frame (right, forward) of every detection
    while stage1["done"] and io.steps - steps0 < n_max and ctrl2.phase != "DONE":
        if (io.steps - steps0) % a.period == 0 and ctrl2.phase not in ("FINAL", "DONE"):
            e = capture(
                object_estimate, "2:SEARCH" if searching else f"2:{ctrl2.phase}", wrist=look is not None
            )
            recent.append(e is not None)
            if e is not None:
                sightings.append(search.to_start(e["right"], e["forward"]))
            if e is not None and first_seen is None:
                first_seen = {
                    "t": round((io.steps - steps0) / FPS, 2),
                    "px": e["px"],
                    "range": round(math.hypot(e["forward"], e["right"]), 3),
                    "searched_m": round(search.travelled, 3),
                }
                o, f, r = truth_nearest(sim, oid, e["forward"], e["right"])
                lock_err = round(math.hypot(e["forward"] - f, e["right"] - r), 3)  # 0.0x: a real object
        est = track.get()
        if searching:
            locked = sum(recent) >= 2
            if locked and est is not None:
                searching = False
            else:
                cmd = search() if not locked else {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
                if cmd is None and sightings and not revisited:
                    # seen in single frames only: back to where it was seen, straight in front, and look again
                    search.revisit(-float(np.median([q[0] for q in sightings])))
                    revisited = True
                    recent.clear()
                    cmd = search()
                if cmd is None:
                    break  # the whole search zone driven, nothing seen
                odo = advance(cmd, "2:SEARCH")
                search.update(odo)
                continue
        if ctrl2.phase in ("FINAL", "DONE"):
            cmd = ctrl2(None, odo)
        elif est is None:  # lost: wait, then search again
            waited += 1
            cmd = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
            if waited > 3 * FPS:
                searching, waited = True, 0
                recent.clear()
        else:
            waited = 0
            phase = ctrl2.phase
            cmd = ctrl2({**est, "right": est["right"] - goal[1]}, odo)  # the controller centres its target
            if phase != "FINAL" and ctrl2.phase == "FINAL":
                f = ctrl2.filt
                _, tf, tr = truth_nearest(sim, oid, f[0], f[1] + goal[1])
                at_final = [round(f[0] - tf, 4), round(f[1] + goal[1] - tr, 4)]
        odo = advance(cmd, f"2:{ctrl2.phase}")
        search.update(odo)
    done2 = ctrl2.phase == "DONE"

    # ------------------------------------------------------------------ stage 3: wrist camera at rest
    io.arm_ramp(travel, rest, "UNFOLD")
    if a.look_pose:  # the gripper as it was at rest
        for _ in range(round(0.5 * FPS)):
            io.tick({GRIPPER_KEY: rest_grip, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, "CLOSE")
    j_before = judge(sim, cam, layout, oid, class_level=True)
    wrist = []
    if done2 and a.wrist:
        expect = np.array([goal[1], goal[0]])  # (right, forward)
        probes = [0.05, -0.10]  # not in view yet: forward 5 cm (stopped short), then 5 cm behind the stop
        probed = 0.0
        for it in range(a.wrist_iters):
            rgb = sim.render("wrist")
            det = per.detect(rgb)
            ks = [
                k
                for k in small_boxes(det, sidx, a.obj_threshold, a.prompt_threshold, [])
                if not sim._wrist_self[
                    int((det["boxes"][k][1] + det["boxes"][k][3]) / 2),
                    int((det["boxes"][k][0] + det["boxes"][k][2]) / 2),
                ]
            ]
            cands = []
            for k, m in zip(ks, owl.masks(rgb, det["boxes"][ks]) if ks else [], strict=True):
                st = mask_floor_stats(wcam, m & ~sim._wrist_self, h_obj / 2)
                if st is None or not (0.5 * lo_len <= max(st["extent"]) <= 1.5 * hi_len + 0.03):
                    continue
                if (
                    np.linalg.norm(st["middle"] - expect) > a.wrist_radius
                ):  # the blind leg is good to a few cm
                    continue
                cands.append((st, m, det["boxes"][k]))
            if not cands:
                per.frame(rgb, [det["boxes"][k] for k in ks], None, f"3:WRIST {it} none")
                wrist.append({"iter": it, "found": False})
                if any(w["found"] for w in wrist) or not probes:
                    break
                d = probes.pop(0)
                probed += d
                move_base(io, d, 0.0, a.odo_error, "3:PROBE")
                expect = expect - [0.0, d]
                continue
            st, m, b = min(cands, key=lambda c: np.linalg.norm(c[0]["middle"] - expect))
            right, fwd = st["middle"]
            _, tf, tr = truth_nearest(sim, oid, fwd, right)
            off = np.array([fwd - goal[0], right - goal[1]])
            wrist.append(
                {
                    "iter": it,
                    "found": True,
                    "offset": np.round(off, 4).tolist(),
                    "est_error": [round(fwd - tf, 4), round(right - tr, 4)],
                }
            )
            per.frame(rgb, [c[2] for c in cands], m, f"3:WRIST {it} off f={off[0]:+.3f} r={off[1]:+.3f}")
            if np.abs(off).max() < a.wrist_tol:
                break
            move_base(io, off[0], off[1], a.odo_error, "3:ADJUST")
            expect = np.array([right - off[1], fwd - off[0]])
        if probed and not any(w["found"] for w in wrist):
            move_base(io, -probed, 0.0, a.odo_error, "3:RETURN")  # never seen: back to where stage 2 stopped
    per.close()
    if overview is not None:
        overview.close()
    j = judge(sim, cam, layout, oid, class_level=True)
    success = bool(j["in_region"] and not io.contacts and done2)
    if success:
        reason = "ok"
    elif io.contacts:
        reason = "contact"
    elif not stage1["done"]:
        reason = "stage1_not_reached"
    elif first_seen is None:
        reason = "not_found"
    elif not done2:
        reason = "timeout"
    else:
        reason = "out_of_region"
    return {
        "target": oid,
        "category": spec["category"],
        "container": container,
        "success": success,
        "reason": reason,
        "in_region": j["in_region"],
        "in_region_before_wrist": j_before["in_region"],
        "contacts": sorted(io.contacts),
        "judged_object": j["object"],
        "stage1": stage1,
        "first_seen": first_seen,
        "lock_error_m": lock_err,  # first lock-on: distance to the nearest object of the category (truth)
        "searched_m": round(search.travelled, 3),
        "est_error_at_final": at_final,  # filtered middle - true middle when the blind leg starts (fwd, right) m
        "wrist": wrist,
        "final": {k: round(float(j[k]), 4) for k in ("forward", "right", "yaw_deg")},
        "final_before_wrist": {k: round(float(j_before[k]), 4) for k in ("forward", "right")},
        "detector": {
            "calls": per.calls,
            "ms_median": round(float(np.median(per.ms)), 1) if per.ms else None,
            "dropped": faults.dropped,
            "false_boxes": faults.added,
            "stage2_boxes": box_cap,
        },
        "look": None if look is None else {"turns": look["turns"], "joint_err": look["joint_err"]},
        "time_s": round((io.steps - steps0) / FPS, 2),
        "wall_s": round(time.time() - t0, 1),
        "start": layout["robot"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    small = [o for o in TARGETS if TARGETS[o]["category"] != "container"]
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument(
        "--targets", nargs="+", default=["m5x40_screw_a", "marker_red", "phillips_screwdriver"], choices=small
    )
    ap.add_argument("--episodes", type=int, default=5, help="Episodes per target.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=90.0, help="Stages 1 and 2 together.")
    ap.add_argument("--odo-error", type=float, default=0.03)
    ap.add_argument("--period", type=int, default=10, help="Control steps (30 Hz) between detector calls.")
    ap.add_argument("--latency", type=int, default=12, help="Control steps from the image to its estimate.")
    ap.add_argument("--lost-s", type=float, default=1.0)
    ap.add_argument(
        "--drop", type=float, default=0.0, help="Injected: share of detector calls that return nothing."
    )
    ap.add_argument(
        "--false-box", type=float, default=0.0, help="Injected: share of calls with a false small box."
    )
    ap.add_argument("--container-threshold", type=float, default=0.25)
    ap.add_argument("--obj-threshold", type=float, default=0.05, help="OWLv2 objectness for a small object.")
    ap.add_argument(
        "--prompt-threshold", type=float, default=0.05, help="Or this score on a small-object prompt."
    )
    ap.add_argument(
        "--room", type=float, default=None, help="Search room along the wall (default: the config's)."
    )
    ap.add_argument("--search-speed", type=float, default=0.08, help="m/s along the wall.")
    ap.add_argument("--dwell", type=float, default=1.5, help="s held still at each end of the search.")
    ap.add_argument(
        "--wrist",
        dest="wrist",
        action="store_true",
        help="Run stage 3 (wrist camera at rest centres the object). Off by default: since stage 2 aims at the middle "
        "of the region it rescued no episode in sim, and a wrong wrist lens model moved a good stop out of the "
        "region; turn it on once the wrist camera's rest pose and lens are calibrated.",
    )
    ap.add_argument("--no-wrist", dest="wrist", action="store_false", help="Skip stage 3 (the default).")
    ap.add_argument("--wrist-iters", type=int, default=6)
    ap.add_argument("--wrist-tol", type=float, default=0.008)
    ap.add_argument(
        "--wrist-radius",
        type=float,
        default=0.06,
        help="Stage 3 takes an object only this close to where expected (stage 2 leaves it within 1-4 cm; a farther "
        "find was the arm's shadow once, 2026-12-07).",
    )
    ap.add_argument(
        "--watchdog-s", type=float, default=300.0, help="Dump the stacks and exit past this per episode."
    )
    ap.add_argument("--resume", action="store_true", help="Keep the episodes of --output, run the others.")
    ap.add_argument(
        "--front-pitch-err",
        type=float,
        default=0.0,
        help="deg: the estimator's front camera model pitched down by this much more than the rendered one.",
    )
    ap.add_argument(
        "--wrist-fovy-model",
        type=float,
        default=None,
        help="deg: the estimator's wrist camera FOV (else the sim's).",
    )
    ap.add_argument(
        "--look-pose",
        action="store_true",
        help="Drive with the arm in LOOK_POSE and run stage 2 on the wrist camera (stage 1 stays on the front camera).",
    )
    ap.add_argument(
        "--look-joint-err",
        type=float,
        default=0.0,
        help="With --look-pose: deg, sigma of a per-episode error of each arm joint at LOOK_POSE (the camera model "
        "stays the one of the exact pose).",
    )
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument(
        "--video-overview",
        action="store_true",
        help="With --video-dir: also <target>_<ep>_overview.mp4, real time, front image beside the overview camera.",
    )
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)
    rng = np.random.default_rng(a.seed)
    prompts = [p for ps in CONTAINER_PROMPTS.values() for p in ps] + SMALL_PROMPTS
    owl = OwlSam(prompts)
    results = []
    if a.resume and a.output and a.output.exists():
        results = json.loads(a.output.read_text())["episodes"]
    done = {(r["target"], r["episode"]) for r in results}
    cams = ("front", "wrist", "overview") if a.video_overview else ("front", "wrist")
    with ParaFlexLeKiwiSim(a.config, cameras=cams) as sim:
        cam = FrontCamera(sim)
        if a.front_pitch_err:  # calibration error: the model looks further down than the rendered camera
            t = math.radians(-a.front_pitch_err)
            rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
            cam.r_bc = cam.r_bc @ rx
        sim._arena_fps = footprints(sim)
        sim._arena_heights = _heights(sim)
        pair = pairing(sim.cfg)
        a.room = a.room if a.room is not None else pair["search_room"]
        try:
            for oid in a.targets:
                for ep in range(a.episodes):
                    layout = sample_arena_layout(sim, rng, paired=True)
                    if layout is None:
                        logging.warning("%s %02d: no layout found", oid, ep)
                        continue
                    video = a.video_dir / f"{oid}_{ep:02d}.mp4" if a.video_dir else None
                    if (oid, ep) in done:
                        continue  # --resume: the layout is drawn all the same, so the later ones stay the same
                    # an episode takes 20-60 s here. Past the watchdog: the stacks to the log and exit (a call that
                    # waits for the GPU sometimes never returns with MuJoCo's EGL rendering in the same process under
                    # WSL); run_set.sh starts again with --resume
                    faulthandler.dump_traceback_later(a.watchdog_s, exit=True)
                    r = run_pipeline(
                        sim, cam, owl, layout, oid, pair["partner"][oid], a, video, seed=a.seed * 1000 + ep
                    )
                    faulthandler.cancel_dump_traceback_later()
                    r["episode"] = ep
                    results.append(r)
                    write_results(a, results)
                    logging.info(
                        "%-22s %02d: %s %-18s final %s before wrist %s wrist %s %.1fs (wall %.0fs)",
                        oid,
                        ep,
                        "OK " if r["success"] else "FAIL",
                        r["reason"],
                        r["final"],
                        r["final_before_wrist"],
                        [w.get("offset") for w in r["wrist"]],
                        r["time_s"],
                        r["wall_s"],
                    )
        except KeyboardInterrupt:
            logging.info("stopped; %d episodes finished", len(results))
    print(json.dumps(write_results(a, results)[0], indent=1))


def write_results(a, results: list[dict]) -> tuple[dict, dict]:
    """Summary per target; with --output the whole run (written after every episode: a stopped run keeps its
    episodes)."""
    summary = {}
    for oid in a.targets:
        rs = [r for r in results if r["target"] == oid]
        if rs:
            reasons: dict[str, int] = {}
            for r in rs:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            summary[oid] = {
                "success": f"{sum(r['success'] for r in rs)}/{len(rs)}",
                "in_region_before_wrist": sum(r["in_region_before_wrist"] for r in rs),
                "stage1_done": sum(r["stage1"]["done"] for r in rs),
                "median_time_s": float(np.median([r["time_s"] for r in rs])),
                "reasons": reasons,
            }
    keys = (
        "seed",
        "odo_error",
        "period",
        "latency",
        "drop",
        "false_box",
        "wrist",
        "obj_threshold",
        "prompt_threshold",
    )
    keys += ("front_pitch_err", "wrist_fovy_model", "look_pose", "look_joint_err")
    head = {k: getattr(a, k) for k in keys}
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps({**head, "summary": summary, "episodes": results}, indent=1))
    return {**head, "summary": summary}, summary


if __name__ == "__main__":
    main()
