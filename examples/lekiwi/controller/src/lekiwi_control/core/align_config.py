"""Settings of the view alignment before every VLA call (navigation/align.py, `script.align`).

Cameras: pinhole models in the base frame of the teammate's calibrated sim (paraflex_sim, real2sim offset set H):
`r` = the camera axes in the base frame (columns: image right, image up, backward along the view; base x right,
y forward, z up), `t` = camera position in that frame, `root_z` = base frame origin above the floor. The wrist camera
is for the arm at `script.poses.home` (it moves with the arm). Check on the robot: the wrist targets below, converted
with this model, land 1-2 cm from the real grasp medians (tools 0.259 vs 0.277 m, markers 0.251 vs 0.262 m,
screws 0.257 vs 0.246 m). The lateral sign is not checked yet (the medians sit near 0): on the first robot run,
watch that `err_m` shrinks between rounds.

Targets: where the object is at the start of the real demonstrations (jjjff/lekiwi-all, first frame of every episode,
OWLv2 boxes, scripts/align_targets_from_dataset.py): picks in the WRIST camera at home (box centre; the front camera
no longer sees an object that close), places in the FRONT camera (top edge of the container: its bottom is cut off
by the image). u, v normalized (0..1, from the top left); z = height above the floor of the point the box gives.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

WRIST_HOME = {  # paraflex_sim WristCamera at the home pose
    "w": 640, "h": 480, "f": 342.85,
    "r": [[0.1765, 0.978, -0.1111], [-0.9811, 0.1839, 0.0605], [0.0797, 0.0983, 0.992]],
    "t": [-0.0117, 0.205, 0.1252], "root_z": 0.0359,
}
FRONT = {  # paraflex_sim FrontCamera (fixed on the base, looks 10 deg up)
    "w": 640, "h": 480, "f": 459.97,
    "r": [[1.0, 0.0, 0.0], [0.0, -0.1736, -0.9848], [0.0, 0.9848, -0.1736]],
    "t": [0.0, 0.13, 0.0321], "root_z": 0.0359,
}


class CameraModelConfig(BaseModel):
    w: int
    h: int
    f: float
    r: list[list[float]]
    t: list[float]
    root_z: float


class AlignTarget(BaseModel):
    camera: str = Field(pattern="^(wrist|front)$")
    point: str = Field("centre", pattern="^(centre|top)$")  # box point measured: centre, or middle of the top edge
    u: float
    v: float
    z: float = 0.0                       # height of that point above the floor (m)
    prompts: list[str] = Field(default_factory=list)  # empty: the category's labels (categories.yaml)


def _targets() -> dict[str, dict[str, Any]]:
    return {
        # picks (wrist at home): median box centre of the real demos (50, 54, 50 episodes)
        "pick/screws": {"camera": "wrist", "u": 0.306, "v": 0.360, "z": 0.005,
                        "prompts": ["screw", "metal screw", "bolt", "nail"]},
        "pick/tools": {"camera": "wrist", "u": 0.2728, "v": 0.4512, "z": 0.012},
        "pick/markers": {"camera": "wrist", "u": 0.3262, "v": 0.3444, "z": 0.008},
        # places (front, arm at carry): median top edge of the container (green / blue box ~5 cm, white bin ~10 cm)
        "place/screws": {"camera": "front", "point": "top", "u": 0.554, "v": 0.742, "z": 0.05},
        "place/tools": {"camera": "front", "point": "top", "u": 0.666, "v": 0.739, "z": 0.05},
        "place/markers": {"camera": "front", "point": "top", "u": 0.566, "v": 0.564, "z": 0.10},
    }


class AlignConfig(BaseModel):
    enabled: bool = False
    # which VLA calls are aligned: the pick (wrist camera) is checked in sim against ground truth. The place (front
    # camera, container rim) is NOT verified: the rim is barely below the front camera, so 1 deg of pitch or 5 mm of
    # rim height moves its range by 6-7 cm; turn it on only after a check on the robot
    stages: list[str] = Field(default_factory=lambda: ["pick"])
    detector: str = "lekiwi_control.perception.owl_detector:make_owl_detector"
    detector_args: dict[str, Any] = Field(default_factory=lambda: {"min_score": 0.03})  # screws score low
    frames: int = Field(3, ge=1)               # detections per look (median)
    min_hits: int = Field(2, ge=1)             # frames with a matching box needed to trust a look
    settle_s: float = Field(0.4, ge=0)         # still before looking
    max_iters: int = Field(2, ge=1)            # look -> move rounds
    tol_m: float = Field(0.06, gt=0)           # no move within this of the target point (75 % of the real demos
                                               # start within 6-7 cm of it; tools p75 6.2, markers 5.8, screws 7.0)
    gate_m: float = Field(0.15, gt=0)          # boxes farther than this from the target point are other objects
    max_turn_deg: float = Field(20.0, gt=0)    # per move (larger corrections are clamped)
    max_drive_m: float = Field(0.08, gt=0)
    speed_m_s: float = Field(0.03, gt=0)
    wrist_mask_u_min: float = Field(0.55, ge=0, le=1)  # wrist boxes centred right of this are the gripper itself
    min_score: float = Field(0.03, ge=0)
    # LeKiwiClient frames are RGB: the host's OpenCV camera converts to RGB, the host JPEG-encodes that array as if
    # BGR and the client decodes it the same way (lekiwi-comp, recorded through the client, has true colours).
    # True only if logs/align/*.jpg show red and blue swapped on the robot.
    real_frames_bgr: bool = False
    snapshot_dir: str | None = "logs/align"   # one annotated jpg per look (what the robot saw and chose); None = off
    targets: dict[str, AlignTarget] = Field(default_factory=lambda: {k: AlignTarget(**v) for k, v in _targets().items()})
    cameras: dict[str, CameraModelConfig] = Field(
        default_factory=lambda: {"wrist": CameraModelConfig(**WRIST_HOME), "front": CameraModelConfig(**FRONT)})
