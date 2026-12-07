"""Configuration loading: default.yaml deep-merged with optional local.yaml (machine-specific, never committed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # examples/lekiwi/controller in a source checkout


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class PathsConfig(BaseModel):
    skills: Path = Path("configs/skills.yaml")
    stations: Path = Path("configs/stations.yaml")
    categories: Path = Path("configs/categories.yaml")  # item label -> category -> container, exact VLA instructions
    slots: Path = Path("configs/slots.yaml")            # fixed seats on the ring
    missions: Path | None = Path("configs/missions.yaml")
    events_log: Path | None = Path("logs/events.jsonl")
    rollouts_log: Path | None = Path("logs/rollouts.jsonl")  # one line per pick / place attempt


class MockConfig(BaseModel):
    """Generic `mock` skills (dummy environment only): wait, report progress, succeed."""

    min_duration_s: float = Field(2.0, ge=0)
    max_duration_s: float = Field(4.0, ge=0)
    progress_steps: int = Field(5, ge=4)


class BaseLimits(BaseModel):
    max_vx_m_s: float = Field(gt=0)
    max_vy_m_s: float = Field(gt=0)
    max_wz_deg_s: float = Field(gt=0)
    max_ttl_ms: int = Field(gt=0)


class WorldConfig(BaseModel):
    initial_station: str | None = "centre"
    objects: list[str] = Field(default_factory=list)


class LogsConfig(BaseModel):
    memory_limit: int = Field(1000, ge=10)


class StreamConfig(BaseModel):
    max_fps: float = Field(10.0, gt=0, le=30)
    jpeg_quality: int = Field(70, ge=10, le=95)
    max_width: int | None = Field(640, ge=64)  # downscale wider frames; null = no resize


class RealMotionConfig(BaseModel):
    """Gated motion on the real LeKiwi (docs/REAL_BACKEND.md). Off unless `enabled` AND the operator
    arms in this session. Arm joints are never commanded except: the gripper (gate 3) and, for
    VLA runs, the whole arm (gate 4). Every base command carries the arm's last observed positions
    (hold), because stock `LeKiwi.send_action` always writes Goal_Position from the `.pos` keys.
    Limits are conservative PLACEHOLDERS; tune with scripts/real_base_creep_test.py."""

    enabled: bool = False             # set true in configs/local.yaml only for supervised tests
    max_vx_m_s: float = Field(0.05, gt=0)
    max_vy_m_s: float = Field(0.05, gt=0)
    max_wz_deg_s: float = Field(20.0, gt=0)
    # Newer observation required for every command (else disarm). Keep it <= real.odom_max_gap_s: a gap
    # longer than that is not integrated into the odometry (2026-12-07: 0.3 s let a flaky link overshoot).
    max_obs_age_s: float = Field(0.2, gt=0)
    # Gripper (dry run): `arm_gripper.pos` accepted only if enabled AND a range is set (clamp).
    gripper_enabled: bool = False
    gripper_range: tuple[float, float] | None = None  # (closed, open) in LeRobot 0-100 units
    # Whole arm (VLA runs, arm poses): all `arm_*.pos` accepted only if enabled; each joint target is
    # limited to `arm_max_step_deg` away from the observed position per command (no jumps).
    arm_enabled: bool = False
    arm_max_step_deg: float = Field(15.0, gt=0)


class OdomScale(BaseModel):
    """Per-axis correction of the odometry integrated from the reported base velocities:
    true motion = scale x reported motion. Measure with scripts/real_base_creep_test.py (tape / odometry)."""

    x: float = Field(1.0, gt=0.5, lt=2.0)
    y: float = Field(1.0, gt=0.5, lt=2.0)
    theta: float = Field(1.0, gt=0.5, lt=2.0)


class RealConfig(BaseModel):
    """LeKiwi client settings (LeRobot 0.7 LeKiwiClientConfig; docs/REAL_BACKEND.md).
    Read-only unless `motion.enabled` and armed."""

    remote_ip: str | None = None  # set in configs/local.yaml, never committed
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556
    connect_timeout_s: int = Field(5, ge=1)
    polling_timeout_ms: int = Field(15, ge=1)
    polling_hz: float = Field(30.0, gt=0, le=200)
    stale_after_s: float = Field(1.0, gt=0)
    cameras: list[str] = Field(default_factory=lambda: ["front", "wrist"])
    stream: StreamConfig = Field(default_factory=StreamConfig)
    motion: RealMotionConfig = Field(default_factory=RealMotionConfig)
    odom_scale: OdomScale = Field(default_factory=OdomScale)
    # Odometry integrates the reported base velocities only across observation gaps up to this long; a longer
    # gap while the base may be moving means lost motion, and the next command disarms (backends/real.py).
    odom_max_gap_s: float = Field(0.2, gt=0)
    # Arming is refused when the observation rate (2 s window) is below this: a second client on the
    # host or a weak link (2026-12-07: 3 Hz) makes odometry unreliable. 0 disables the check.
    min_obs_rate_hz: float = Field(25.0, ge=0)


class ParaflexConfig(BaseModel):
    """Environment `paraflex`: the teammate's MuJoCo port of the Isaac ParaFlex LeKiwi scene
    (examples/lekiwi/paraflex_sim, `ParaFlexLeKiwiSim`), stepped in real time in a thread. Actions and
    observations are the real LeKiwi client's keys and units (arm degrees of the real calibration)."""

    sim_dir: Path = Path("../paraflex_sim")      # relative to examples/lekiwi/controller
    scene: str = "arena_final.yaml"              # 1.8 x 1.8 m arena with every object of the final scene
    fps: int = Field(30, ge=5, le=60)             # control/physics rate (the sim's own fps)
    realtime: bool = True                         # false: step as fast as possible (tests)
    render_hz: float = Field(10.0, gt=0, le=30)   # camera frames for the dashboard / video
    cameras: list[str] = Field(default_factory=lambda: ["front", "wrist", "overview"])
    overview: dict[str, Any] = Field(default_factory=lambda: {"distance": 2.4, "elevation_deg": -60.0,
                                                               "azimuth_deg": 90.0, "lookat": [0.0, 0.0, 0.0],
                                                               "width": 640, "height": 480})
    jpeg: bool = True                             # the sim's JPEG round trip (as the dataset images)
    command_ttl_s: float = Field(0.5, gt=0)       # base velocity expires after this without a new command
    stale_after_s: float = Field(1.0, gt=0)
    seed: int = 0
    start_yaw_deg: float = 0.0                    # robot heading at the centre (0 = facing the white bin seat)
    seat_noise_m: float = Field(0.0, ge=0)        # random placement error of every object (uniform disc)
    # seat name (configs/slots.yaml) -> object id in the scene. Seat names follow the teammate's task names
    # (final_tool_phillips / _slotted / _cutter); which contest screwdriver is "big" / "small" is not assumed.
    objects: dict[str, str] = Field(default_factory=lambda: {
        "white_bin": "mesh_pen_cup", "green_box": "green_box", "blue_box": "blue_box",
        "tool_phillips": "phillips_screwdriver", "tool_slotted": "slotted_screwdriver",
        "tool_cutter": "cutter", "blue_marker": "marker_blue", "red_marker": "marker_red",
        "screw_1": "m5x40_screw_a", "screw_2": "m5x40_screw_b"})
    grasp_radius_m: float = Field(0.07, gt=0)    # mock VLA: object within this of the gripper point -> grasped
    place_radius_m: float = Field(0.12, gt=0)    # mock VLA: gripper point within this of the container -> in it
    stream: StreamConfig = Field(default_factory=StreamConfig)


class CircleConfig(BaseModel):
    """Base motion on the ring (navigation/motion.py, navigation/slots.py). The robot starts at the
    centre, facing heading 0 of the seat table. Every number is a PLACEHOLDER to tune on the robot."""

    hfov_deg: float = Field(100.0, gt=0, lt=180)   # front camera horizontal FOV (PROVISIONAL)
    start_heading_deg: float = 0.0                 # odometry heading the robot faces at start
    scan_wz_deg_s: float = Field(30.0, gt=0)       # fastest turn
    k_yaw: float = Field(2.0, gt=0)                # 1/s
    yaw_tol_deg: float = Field(3.0, gt=0)
    seat_yaw_tol_deg: float = Field(1.0, gt=0)     # turns to a seat (no visual correction afterwards)
    min_wz_deg_s: float = Field(4.0, ge=0)
    max_speed_m_s: float = Field(0.08, gt=0)       # keep <= base_limits.max_vx_m_s
    min_speed_m_s: float = Field(0.015, gt=0)
    back_speed_m_s: float = Field(0.03, gt=0)      # backing up to a seat standoff
    scan_settle_s: float = Field(0.3, ge=0)        # wait before reading detections (slot refine)
    centre_tol_m: float = Field(0.03, gt=0)
    via_radius_m: float = Field(0.12, ge=0)        # direct route: back out to this radius before the next seat
    k_lin: float = Field(1.0, gt=0)
    return_timeout_s: float = Field(40.0, gt=0)
    keep_in_radius_m: float = Field(0.6, gt=0)     # odometry circle around the start pose (PLACEHOLDER)
    keep_in_slow_band_m: float = Field(0.1, ge=0)
    control_hz: float = Field(10.0, gt=0, le=30)   # act() rate (host loop <= 30 Hz)
    detector: str | None = None                    # "module:factory" open-vocabulary detector (dashboard overlay)
    detector_args: dict[str, Any] = Field(default_factory=dict)


ARM_KEYS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
            "arm_wrist_flex.pos", "arm_wrist_roll.pos")
# Degrees of the real arm calibration (dataset units), from the teammate's sim (paraflex_sim):
#   home  = the real rest pose (paraflex.yaml arm_start, median of the real set; the VLA demos start and end there)
#   carry = held while driving (see below; was nav_box.TRAVEL_POSE)
ARM_POSES: dict[str, dict[str, float]] = {
    "home": dict(zip(ARM_KEYS, (-4.70, -103.78, 96.44, 77.62, 8.83), strict=True)) | {"arm_gripper.pos": 2.02},
    # carry: lower than the old TRAVEL_POSE (elbow 40, wrist 0), wrist camera looking ahead; chosen on the real
    # robot 2026-12-07 (logs/arm_carry_193608_*.jpg: front camera unobstructed)
    "carry": dict(zip(ARM_KEYS, (-4.7, -103.8, 70.0, 40.0, 8.8), strict=True)) | {"arm_gripper.pos": 2.02},
}


class VlaRunConfig(BaseModel):
    """When a VLA run is over and when it is run again (skills/vla.py VlaStopRule, VlaSkill)."""

    # Stop rule and retries of every VLA execution (pick / place), author's design 2026-12-07:
    min_run_s: float = Field(2.0, ge=0)           # the stop rule is not checked before this
    still_s: float = Field(2.0, gt=0)             # done: no joint moved more than still_tol_deg over this long...
    still_tol_deg: float = Field(1.5, gt=0)       # ...(servo noise allowance)...
    home_tol_deg: float = Field(15.0, gt=0)       # ...and every joint within this of home
    attempt_timeout_s: float = Field(20.0, gt=0)  # not done by then: near home -> done, else arm home + run again
                                                  # (demo episodes up to 20.8 s, 90% under 18.7 s)
    max_attempts: int = Field(3, ge=1)            # VLA runs per pick / place, the first included
    gripper_empty_max: float = Field(4.0, ge=0)   # after pick: at or below = closed on nothing (rest 2.0; real cube 7.3-8.6)
    gripper_open_min: float = Field(40.0, ge=0)   # place: released if the gripper reached this during the run


class MockVlaConfig(BaseModel):
    """Mock VLA (paraflex only): a timed arm trajectory instead of the model."""

    speed: float = Field(1.0, gt=0)               # >1 = faster motion (tests)
    holding_gripper: float = Field(8.0, ge=0, le=100)    # jaw command on an item (real cube reads 7.3-8.6)
    open_gripper: float = Field(60.0, ge=0, le=100)


class SmolVlaConfig(BaseModel):
    """Real VLA (`script.policy: smolvla`), run in-process with lerobot (skills/smolvla.py) as the
    teammate's paraflex_sim/eval_smolvla.py does. The saved preprocessor renames front / wrist to
    camera1 / camera2 (the training rename map); the device comes from the saved policy config."""

    path: str = "Maxwell-HSU/lekiwi-final-smolvla-real"  # Hub id or local pretrained_model dir
    subfolder: str | None = "checkpoint-030000"     # checkpoint dir inside a Hub repo (only it is downloaded)
    revision: str | None = None                     # Hub revision (default: main)
    fps: float = Field(30.0, gt=0)                  # action rate of the training data
    n_action_steps: int | None = Field(None, ge=1)  # actions used per chunk; null = the policy's own


class DryRunConfig(BaseModel):
    """Dry-run mobility test (missions dry_centre / dry_direct): the scripted route; at every seat just
    open and close the gripper. No VLA, no arm poses, no retries, no success checks. The real robot's
    recorded range is about 1 (closed) to 97 (open) in jjjff/lekiwi-all."""

    open: float | None = Field(60.0, ge=0, le=100)
    closed: float | None = Field(2.0, ge=0, le=100)
    move_s: float = Field(1.5, gt=0)   # keep sending the target this long
    wait_s: float = Field(1.0, ge=0)   # pause open, before closing


class ScriptConfig(BaseModel):
    """Scripted controller (docs/HIGH_LEVEL_CONTROLLER.md). Route = seat table + `order`;
    arm: home before every VLA call, carry after."""

    order: list[str] = Field(default_factory=list)   # item seat names; empty = seat-table order
    pick_retries: int = Field(1, ge=0)
    place_retries: int = Field(1, ge=0)
    min_time_for_retry_s: float = Field(60.0, ge=0)  # no retries when less run time is left
    policy: str = Field("mock", pattern="^(mock|smolvla)$")
    vla: VlaRunConfig = Field(default_factory=VlaRunConfig)
    mock_vla: MockVlaConfig = Field(default_factory=MockVlaConfig)
    smolvla: SmolVlaConfig = Field(default_factory=SmolVlaConfig)
    poses: dict[str, dict[str, float]] = Field(default_factory=lambda: {k: dict(v) for k, v in ARM_POSES.items()})
    pose_tol_deg: float = Field(6.0, gt=0)         # arm_pose: reached when every joint is within this (a held
                                                   # marker sags carry 4.1 deg on the real robot, 2026-12-07)
    pose_timeout_s: float = Field(10.0, gt=0)
    pose_ramp_s: float = Field(1.5, gt=0)          # arm_pose: interpolate to the target over this long
    gripper_hold_offset: float = Field(0.0, ge=0)  # carry: hold this much tighter than observed
    dry: DryRunConfig = Field(default_factory=DryRunConfig)


class TaskConfig(BaseModel):
    """Mission settings; a mission's `settings` (configs/missions.yaml) override these."""

    competition_mode: bool = True        # True: automatic verification; False: human Pass/Fail per step (dev)
    ignore_failures: bool = False        # demo: one attempt per pick / place, carry on whatever the result
    max_skips: int = Field(1, ge=0)      # a skipped item is retried in this many later rounds
    time_limit_s: float = Field(600.0, gt=0)     # contest: 10 minutes
    script_dry: bool = False             # dry-run mobility test (gripper open/close instead of the VLA)
    script_variant: str = Field("centre", pattern="^(centre|direct)$")  # back to the centre after each subtask, or not
    slot_refine_deg: float = Field(0.0, ge=0, le=30)  # centre a matching detection within this of the seat heading
    keep_queue_items: int = Field(60, ge=10)     # older finished queue items are pruned


class CapLlmConfig(BaseModel):
    """The code-writing model. `fake` = a scripted reply list (tests, no network); `openrouter` =
    OpenAI-compatible chat API at openrouter.ai. The key is read from the environment variable
    `api_key_env` or the file `api_key_file` (configs/local.yaml only, never committed)."""

    provider: str = Field("fake", pattern="^(fake|openrouter)$")
    model: str | None = None              # OpenRouter model id; set in configs/local.yaml
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    api_key_file: Path | None = None
    temperature: float = Field(0.2, ge=0, le=2)
    max_tokens: int = Field(2000, ge=64)
    timeout_s: float = Field(90.0, gt=0)
    fake_replies: Path | None = None      # provider fake: YAML list of replies (strings)


class CapGuardConfig(BaseModel):
    """inference_vla() checks before the VLA runs (DESIGN values, tune on the robot): the target
    detection must be within these of bearing 0 and of the category's standoff (configs/slots.yaml)."""

    bearing_tol_deg: float = Field(6.0, gt=0)
    distance_tol_m: float = Field(0.05, gt=0)
    # The target is usually out of view at the stopping distance (front camera blind below ~0.35 m): the check
    # uses the last sighting, carried along by odometry, if at most this much driving / turning happened since.
    max_track_m: float = Field(0.6, gt=0)
    max_track_deg: float = Field(90.0, gt=0)


class CapOracleConfig(BaseModel):
    """Ground-truth detector for dummy / paraflex (cap/world.py): object positions projected through
    perception.camera_model.CameraModel. Object sizes are SIM STAND-INS, not measurements; small
    or far objects drop out by the camera model's minimum box size and `max_range_m`."""

    max_range_m: float = Field(1.6, gt=0)
    distance_noise_m: float = Field(0.0, ge=0)
    bearing_noise_deg: float = Field(0.0, ge=0)
    seed: int = 0
    size_by_category: dict[str, tuple[float, float]] = Field(default_factory=lambda: {
        "screws": (0.006, 0.012), "markers": (0.008, 0.014), "tools": (0.015, 0.025)})  # (radius, height) m
    container_size: tuple[float, float] = (0.08, 0.08)
    min_box_px: float = Field(4.0, ge=0)          # smaller boxes are not detected
    box_noise_px: float = Field(0.0, ge=0)        # Gaussian noise on every box edge (pixels)


class CapCameraConfig(BaseModel):
    """The REAL front camera for detect_obs() distances (cap/geometry.py). UNKNOWN until measured by the
    team: put the values in configs/local.yaml. Robot frame: x forward, y left, z up from the floor,
    origin = robot centre. Focal length: fx_px (calibration) or hfov_deg."""

    width: int | None = None          # pixels of the frames the detector gets
    height: int | None = None
    hfov_deg: float | None = None
    fx_px: float | None = None
    fy_px: float | None = None
    cx_px: float | None = None
    cy_px: float | None = None
    mount_x_m: float | None = None    # lens ahead of the robot centre
    mount_y_m: float = 0.0            # lens left of the centre line
    mount_z_m: float | None = None    # lens above the floor
    pitch_down_deg: float | None = None
    yaw_deg: float = 0.0


class CapDetectorConfig(BaseModel):
    """Where detect_obs() gets its boxes. oracle: sim / dummy ground truth (no images). service: the YOLO
    detector service (scripts/detector_service.py) on the newest front frame; its address goes in
    configs/local.yaml (usually an SSH tunnel to the GPU host)."""

    source: Literal["oracle", "service"] = "oracle"
    url: str | None = None
    timeout_s: float = Field(5.0, gt=0)
    conf: float = Field(0.35, ge=0.0, le=1.0)
    xnms_iou: float = Field(0.5, ge=0.0, le=1.0)     # overlapping boxes of different labels: keep the best
    # Freshness: after any robot motion (drive, turn, arm), wait for a frame taken at least `settle_s` after the
    # motion ended; with no motion since the last detection, return that detection again (no new call).
    settle_s: float = Field(0.3, ge=0.0)
    frame_timeout_s: float = Field(3.0, gt=0)


class CapVisionConfig(BaseModel):
    """detect_obs_vlm() / ask_vision(): a vision model (OpenRouter) on a camera image, only when the agent
    calls them (cap/vision.py). Paid per call."""

    enabled: bool = True
    model: str | None = None          # None: cap.llm.model
    max_calls_per_run: int = Field(20, ge=0)
    max_tokens: int = Field(1500, gt=0)
    image_max_width: int = Field(640, gt=0)


class CapRecordConfig(BaseModel):
    """Camera recording for the dashboard's replay page (/replay.html): JPEG frames in
    <log_dir>/<run_id>/frames/<camera>/, indexed in <log_dir>/<run_id>/frames.jsonl."""

    fps: float = Field(4.0, ge=0)            # 0 = off
    cameras: list[str] = Field(default_factory=lambda: ["front", "wrist", "overview"])   # missing ones are skipped
    max_width: int = Field(480, ge=64)
    quality: int = Field(70, ge=10, le=95)


class CapConfig(BaseModel):
    """Code-as-policy controller (docs/CAP.md). Each turn the model writes one short Python program
    that calls the tools in cap/tools.py; the program runs, and its output is the next turn's input."""

    prompts_dir: Path = Path("configs/cap/prompts")
    task: str = "sort_items"                 # prompts/tasks/<task>/
    llm: CapLlmConfig = Field(default_factory=CapLlmConfig)
    max_turns: int = Field(40, ge=1)
    history_turns: int = Field(4, ge=1)      # earlier turns kept in the chat (images only on the latest)
    turn_timeout_s: float = Field(150.0, gt=0)   # one program, wall clock
    max_calls_per_turn: int = Field(60, ge=1)    # tool calls per program (approach_and_* use up to ~30)
    approach_blind_leg_m: float = Field(0.45, gt=0)   # approach_and_*: longest last leg driven blind
    approach_search_step_deg: float = Field(40.0, gt=0, le=90)
    max_forward_m: float = Field(1.0, gt=0)      # move_forward() per call
    max_backward_m: float = Field(0.30, gt=0)
    max_rotate_deg: float = Field(180.0, gt=0, le=180)
    send_images: bool = True                 # front + wrist frames each turn (when the backend has them)
    image_max_width: int = Field(512, ge=64)
    guard: CapGuardConfig = Field(default_factory=CapGuardConfig)
    oracle: CapOracleConfig = Field(default_factory=CapOracleConfig)
    camera: CapCameraConfig = Field(default_factory=CapCameraConfig)
    vision: CapVisionConfig = Field(default_factory=CapVisionConfig)
    detector: CapDetectorConfig = Field(default_factory=CapDetectorConfig)
    log_dir: Path | None = Path("logs/cap")  # one JSONL per run: prompts (text), replies, code, output
    record: CapRecordConfig = Field(default_factory=CapRecordConfig)


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    environment: str = "dummy"
    controller: str = "human"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    mock: MockConfig = Field(default_factory=MockConfig)
    base_limits: BaseLimits
    world: WorldConfig = Field(default_factory=WorldConfig)
    logs: LogsConfig = Field(default_factory=LogsConfig)
    real: RealConfig = Field(default_factory=RealConfig)
    paraflex: ParaflexConfig = Field(default_factory=ParaflexConfig)
    circle: CircleConfig = Field(default_factory=CircleConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    script: ScriptConfig = Field(default_factory=ScriptConfig)
    cap: CapConfig = Field(default_factory=CapConfig)
    root: Path = PACKAGE_ROOT  # base for relative paths

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.root / path)


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return data


def default_config_path() -> Path:
    cwd_path = Path.cwd() / "configs" / "default.yaml"
    return cwd_path if cwd_path.exists() else PACKAGE_ROOT / "configs" / "default.yaml"


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    use_local: bool = True,
) -> AppConfig:
    """Load `path` (default configs/default.yaml), merge `local.yaml` next to it, then `overrides`."""
    cfg_path = Path(path) if path else default_config_path()
    cfg_path = cfg_path.resolve()
    data = _read_yaml(cfg_path)
    local = cfg_path.parent / "local.yaml"
    if use_local and local.exists():
        data = deep_merge(data, _read_yaml(local))
    if overrides:
        data = deep_merge(data, overrides)
    data.setdefault("root", str(cfg_path.parent.parent))
    return AppConfig.model_validate(data)


def read_yaml_list(path: Path, key: str) -> list[dict[str, Any]]:
    data = _read_yaml(path)
    items = data.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f"{path}: `{key}` must be a list")
    return items
