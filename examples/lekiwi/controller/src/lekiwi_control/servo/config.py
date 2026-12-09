"""Settings of the visual-servo mission (configs/servo.yaml).

Goals are PIXELS (normalized u right, v down, 0..1) of real frames: where the item (grab, wrist camera) or the box (place,
front camera) sits in the first frame of the Maxwell-HSU/lekiwi-comp episodes, which all start with the base standing
still at the arm pose `pose`. "At goal" is decided in pixels only; the camera models (sim-calibrated, lekiwi-all home
pose, distortion unknown) only size the steps and place sightings on the odometry map.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from ..core.align_config import FRONT, WRIST_HOME, CameraModelConfig

# lekiwi-comp: median arm state at the first frame of all 400 episodes (grab and place alike, base still);
# pan varies +-12 deg between episodes, everything else < 2 deg.
COMP_START_POSE = {"arm_shoulder_pan.pos": 2.2, "arm_shoulder_lift.pos": -103.1, "arm_elbow_flex.pos": 96.2,
                   "arm_wrist_flex.pos": 73.6, "arm_wrist_roll.pos": 0.0, "arm_gripper.pos": 2.0}


class YoloConfig(BaseModel):
    repo: str = "SHINE676767/lekiwi-yolo"   # Hub repo, or a local directory holding `file`
    file: str = "best.pt"
    imgsz: int = Field(960, gt=0)            # as trained
    conf: float = Field(0.4, ge=0, le=1)
    device: str | None = None                # None: ultralytics picks (GPU if any)
    # LeKiwiClient frames: the host's OpenCV camera converts to RGB, JPEG-encodes that array as if BGR and the
    # client decodes it the same way, so the client returns RGB (lekiwi-comp, recorded through the client, decodes
    # with true colours). True only if the startup snapshot shows red and blue swapped.
    frames_bgr: bool = False


class OwlConfig(BaseModel):
    model: str = "google/owlv2-base-patch16-ensemble"
    device: str = "cuda"
    # prompt -> (servo class name, minimum score). Scores on the real runs 2026-12-09: red marker 0.66-0.69, blue
    # marker 0.50, screwdriver 0.34-0.54, blue box 0.38-0.72, green box 0.66-0.69, white bin 0.47-0.62; the gripper
    # reads as "white mesh trash bin" up to 0.34 (hence 0.4). Screws score low on OWLv2 (navigation/align: 0.03).
    prompts: dict[str, tuple[str, float]] = Field(default_factory=lambda: {
        "red marker": ("red_marker", 0.3), "blue marker": ("blue_marker", 0.3), "screw": ("screw", 0.15),
        "screwdriver": ("big_screwdriver", 0.3), "box cutter": ("tool_cutter", 0.25),
        "white mesh trash bin": ("white_bin", 0.4), "green plastic box": ("green_box", 0.3),
        "blue plastic box": ("blue_box", 0.3),
        # the arena's stand feet: OWLv2 calls the bolt on a stand's pole `screw` (0.33, real run 2026-12-09 03:38);
        # not an item, only used to drop screws on or above a foot (stand_margin, stand_above)
        "black tripod foot": ("stand", 0.10), "black plastic stand base": ("stand", 0.10)})
    # wrist only: "screw" scored 0.08-0.13 on a screw lying plainly at the grab point (real run 2026-12-09 04:15) and
    # found 0 of 5 demo grab-start screws; this finds all 5 (0.16-0.25). On the front it doubles the false screws.
    wrist_prompts: dict[str, tuple[str, float]] = Field(default_factory=lambda: {
        "silver screw lying on the floor": ("screw", 0.15)})


class PixelGoal(BaseModel):
    camera: Literal["front", "wrist"]
    point: Literal["centre", "top", "bottom"] = "centre"  # which point of the box is compared
    u: float = Field(ge=0, le=1)
    v: float = Field(ge=0, le=1)
    tol: float = Field(0.05, gt=0)   # at goal: |dv| <= tol and |du| <= tol_u (normalized)
    tol_u: float | None = Field(None, gt=0)  # horizontal tolerance if different (the boxes' u varies a lot in the demos)
    z: float = Field(0.0, ge=0)      # height of that point above the floor (step-size model only)
    measured: bool = False           # False: placeholder guess, not from the demos


    def tols(self) -> tuple[float, float]:
        return (self.tol_u or self.tol, self.tol)


class CategoryGoals(BaseModel):
    grab: PixelGoal
    place: PixelGoal
    # after the grab VLA: the gripper reads above this when it holds the item (lekiwi-comp grab ends: screw ~3.0,
    # tool ~5-6, marker ~7.4; empty rest 1.8-2.0)
    holding_min: float = Field(2.4, ge=0)


class ColourBox(BaseModel):
    """HSV range (OpenCV: H 0-180) of a box with a distinctive colour, the fallback when YOLO misses it."""

    lo: tuple[int, int, int]
    hi: tuple[int, int, int]


class ScanConfig(BaseModel):
    step_deg: float = Field(40.0, gt=0, le=90)   # front HFOV ~70 deg (f 460 px at 640)
    settle_s: float = Field(0.4, ge=0)           # base still before the frames are used
    frames: int = Field(2, ge=1)                 # detections must be in all of them
    empty_sweeps: int = Field(2, ge=1)           # full turns without an unsorted item -> field empty
    # a detection that keeps its pixel box (iou >= own_iou) while the base moved own_moved_m / own_moved_deg is on
    # the robot; compared with the last own_history looks of the same arm state (holding or not)
    own_iou: float = Field(0.7, gt=0, le=1)
    own_moved_m: float = Field(0.05, gt=0)
    own_moved_deg: float = Field(8.0, gt=0)
    own_history: int = Field(30, ge=1)
    # continuous sweep: turn without stopping while detecting on every frame pair (OWL ~100 ms for both cameras on
    # the RTX 5090: ~2 deg a frame at 20 deg/s, the 70 deg view holds an item for ~30 frames); stop once an item
    # has spin_hits frames, then one still look. false: the old turn-stop-look steps of step_deg
    continuous: bool = True
    spin_wz_deg_s: float = Field(20.0, gt=0)
    spin_hits: int = Field(3, ge=1)


class ApproachConfig(BaseModel):
    # wrist at the start pose sees the floor ~0.15-0.33 m ahead (model); the front from ~0.35 m (its bottom row)
    handoff_m: float = Field(0.36, gt=0)         # item this close (front estimate): creep until the wrist sees it
    max_step_m: float = Field(0.25, gt=0)        # drive at most this far between looks
    creep_m: float = Field(0.04, gt=0)           # item lost below the front image: creep forward to find it
    creep_steps: int = Field(4, ge=0)
    creep_min_m: float = Field(0.15, ge=0)       # no creeping once the map puts the item closer (wrist's near edge)
    gate_m: float = Field(0.25, gt=0)            # a sighting this close to the tracked position is the same item
    box_far_v: float = Field(0.95, gt=0, le=1)   # box bottom edge above this row: still far (front estimate)
    max_steps: int = Field(12, ge=1)
    turn_tol_deg: float = Field(1.0, gt=0)
    # tracking on the move (servo.track_drive): detect on every new frame pair while driving
    lost_s: float = Field(2.0, gt=0)             # no sighting for this long: lost
    drive_turn_deg: float = Field(25.0, gt=0)    # aim further off than this: turn in place first
    track_timeout_s: float = Field(30.0, gt=0)


class PixelServoConfig(BaseModel):
    gain: float = Field(0.8, gt=0, le=1)
    max_iters: int = Field(6, ge=1)
    max_drive_m: float = Field(0.10, gt=0)
    max_turn_deg: float = Field(15.0, gt=0)
    min_drive_m: float = Field(0.006, ge=0)       # smaller steps are raised to this (drive_straight stops at 5 mm)
    min_turn_deg: float = Field(0.8, ge=0)        # ... or to this turn
    diverge_ratio: float = Field(1.15, gt=1)     # error grew by more than this (+0.01) after a move...
    diverge_count: int = Field(2, ge=1)          # ...this many times in a row -> stop (sign / model wrong)
    track_gate: float = Field(0.25, gt=0)        # normalized: the target's next sighting is this close to predicted


class ServoConfig(BaseModel):
    detector: str = Field("owl", pattern="^(owl|yolo)$")
    owl: OwlConfig = Field(default_factory=OwlConfig)
    yolo: YoloConfig = Field(default_factory=YoloConfig)
    # YOLO class -> item category (configs/categories.yaml names) ...
    items: dict[str, str] = Field(default_factory=lambda: {
        "red_marker": "markers", "blue_marker": "markers", "screw": "screws",
        "big_screwdriver": "tools", "small_screwdriver": "tools", "tool_cutter": "tools"})
    # ... and container class -> the category it takes
    containers: dict[str, str] = Field(default_factory=lambda: {
        "white_bin": "markers", "green_box": "screws", "blue_box": "tools"})
    goals: dict[str, CategoryGoals]
    pose: dict[str, float] = Field(default_factory=lambda: dict(COMP_START_POSE))
    cameras: dict[str, CameraModelConfig] = Field(
        default_factory=lambda: {"front": CameraModelConfig(**FRONT), "wrist": CameraModelConfig(**WRIST_HOME)})
    scan: ScanConfig = Field(default_factory=ScanConfig)
    approach: ApproachConfig = Field(default_factory=ApproachConfig)
    servo: PixelServoConfig = Field(default_factory=PixelServoConfig)
    front_floor_v_min: float = Field(0.62, ge=0, le=1)  # front: an item whose box bottom is above this row is not
                                                         # on the floor (held, in a box, on the wall)
    wrist_mask_u_min: float = Field(0.55, ge=0, le=1)    # wrist: the gripper (and a held item) is right of this
    front_item_max_h: float = Field(0.25, gt=0)          # front: taller item boxes are not on the floor (poles)
    wrist_item_max_area: float = Field(0.2, gt=0)        # wrist: larger item boxes are false (a screwdriver ~0.1)
    container_max_area: float = Field(0.6, gt=0)         # larger container boxes are ignored as false
    # Front camera: YOLO finds the green box at place distance in 4 of ~35 lekiwi-comp place starts; its colour is
    # unmistakable (measured on those frames: H 27-30, S 88-101, V 177-188; blue box H 99-101, S 187-215). A box
    # YOLO does not report is added from this colour mask (largest blob of at least colour_min_area of the image).
    colour_boxes: dict[str, ColourBox] = Field(default_factory=lambda: {
        "green_box": ColourBox(lo=(22, 55, 110), hi=(36, 170, 240)),
        "blue_box": ColourBox(lo=(95, 140, 90), hi=(107, 255, 240))})
    colour_min_area: float = Field(0.015, gt=0)
    # a screw box this close to a stand foot box, or above it (up to stand_above), is the foot or the bolt on its pole
    # (real runs 2026-12-09: pole bolts 0.07-0.16 above the foot's top as `screw` 0.24-0.36)
    stand_margin: float = Field(0.03, ge=0)
    stand_above: float = Field(0.25, ge=0)
    stand_max_w: float = Field(0.15, gt=0)               # wider `stand` boxes are not one foot (OWLv2 also boxes whole walls)
    # before a VLA place into a colour box: the wrist must see it (it does in 7 of 8 sampled screw / tool demo place
    # starts; real run 2026-12-09: the front top-edge goal let a place start ~0.4 m out and the tool fell outside)
    place_wrist_creeps: int = Field(4, ge=0)             # forward steps at most until it does (then place anyway)
    place_creep_m: float = Field(0.03, gt=0)
    merge_radius_m: float = Field(0.10, gt=0)            # map: sightings this close are one object
    map_max_m: float = Field(1.2, gt=0)                  # map: sightings farther from the start spot are outside the
                                                         # arena (real targets <= 0.87 m, false ones 2.9-3.9 m)
    box_keepout_m: float = Field(0.08, ge=0)             # map: items within this of a known box's edge (its middle +
                                                         # radius) are in it: never grabbed
    push_m: float = Field(0.12, gt=0)                    # VLA grab: target this far past the grab point = pushed away
    push_watch_s: float = Field(0.05, ge=0)              # VLA grab: pause between front glances; 0 = no push watch
    judge_timeout_s: float = Field(15.0, gt=0)           # Claude judge (--judge): no answer by then = local check
    gripper_held_max: float = Field(12.0, gt=0)          # judge: a 'held' with the gripper above this is half open,
                                                         # not a grasp (held / closed on nothing 7.3-8.7, half open 30+)
    box_misses_max: int = Field(2, ge=1)                 # deliveries without finding a known box before its category
                                                         # is left alone
    field_checks: int = Field(2, ge=0)                   # judge: before ending on an empty field, ask this often
    field_check_stop_m: float = Field(0.30, gt=0)        # ... then drive to this far from what it saw (OWL sees it
    field_check_max_m: float = Field(0.60, gt=0)         # closer) but at most this far, and sweep again
    regrab_max: int = Field(2, ge=0)                     # pushed away: reposition the base and grab again this often
    max_failures: int = Field(2, ge=1)                   # grab attempts per item before it is skipped
    backoff_m: float = Field(0.15, ge=0)                 # after a grab / place: back straight this far first
    carry_pan_deg: float = Field(30.0, ge=-90, le=90)    # carrying to the box: home pose with shoulder_pan turned this
                                                         # far, so the held item stays out of the front camera; back to
                                                         # home before the place. 0 = carry at home (old behaviour)
    keep_in_radius_m: float = Field(1.0, gt=0)           # odometry fence around the start spot (arena centre)
    time_limit_s: float = Field(600.0, gt=0)
    log_dir: str = "logs/servo"

    @model_validator(mode="after")
    def _check(self) -> ServoConfig:
        cats = set(self.items.values()) | set(self.containers.values())
        missing = cats - set(self.goals)
        if missing:
            raise ValueError(f"servo goals missing for {sorted(missing)}")
        for c in ("front", "wrist"):
            if c not in self.cameras:
                raise ValueError(f"camera model {c!r} missing")
        from ..navigation.align import Pinhole  # noqa: PLC0415
        from .vision import jacobian  # noqa: PLC0415

        for cat, g in self.goals.items():
            for k in ("grab", "place"):
                goal = getattr(g, k)
                jac = jacobian(Pinhole(self.cameras[goal.camera]), goal)
                if jac is None or abs(float(jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0])) < 1e-6:
                    raise ValueError(f"goals.{cat}.{k}: the {goal.camera} ray at ({goal.u}, {goal.v}) does not meet "
                                     f"the plane z={goal.z} m; the servo could not size its steps (lower z)")
        return self

    def container_for(self, category: str) -> str:
        for cls, cat in self.containers.items():
            if cat == category:
                return cls
        raise KeyError(category)

    def placeholders(self) -> list[str]:
        return [f"{c}.{k}" for c, g in self.goals.items() for k in ("grab", "place") if not getattr(g, k).measured]


def load_servo_config(path: str | Path) -> ServoConfig:
    with open(path) as f:
        return ServoConfig.model_validate(yaml.safe_load(f) or {})
