# Real LeKiwi backend (READ-ONLY by default; gated base motion)

> 2026-12-06: base motion can be enabled behind two gates; see "Gated base motion" at the end. With the default config (`real.motion.enabled: false`) everything below about read-only still holds.

The `real` environment observes a LeKiwi through stock LeRobot 0.7 `LeKiwiClient`: joint positions, base velocities and the two cameras. **It never sends a command.** Base jog, manual skills and policies stay disabled in `real`; Stop sends nothing (see "Stop" below).

Code: `src/lekiwi_control/backends/real.py`, camera encoding `src/lekiwi_control/core/jpeg.py`, probe `scripts/probe_real.py`. API: `src/lekiwi_control/api/app.py` (`/api/robot/*`).

## Ground truth: LeRobot 0.7.0 source

Read from the `lerobot==0.7.0` wheel (`lerobot/robots/lekiwi/`), then exercised against a fake host that uses the same ZMQ socket setup as `lekiwi_host.py` (localhost, real `LeKiwiClient`). Paths below are relative to `lerobot/robots/lekiwi/`.

### Config (`config_lekiwi.py`)

| `LeKiwiClientConfig` field | Default | Line |
|---|---|---|
| `remote_ip: str` | required | 89 |
| `port_zmq_cmd` | 5555 | 90 |
| `port_zmq_observations` | 5556 | 91 |
| `teleop_keys` | w/s/a/d/z/x/r/f/q | 93 |
| `cameras` | `lekiwi_cameras_config()`: `front` 640×480 `/dev/video0` ROTATE_180, `wrist` w480×h640 `/dev/video2` ROTATE_90 | 24–42, 110 |
| `polling_timeout_ms` | 15 | 112 |
| `connect_timeout_s` | 5 | 113 |
| `id` (from `RobotConfig`) | None | `robots/config.py:25` |

Host side (`LeKiwiHostConfig`, 72–82): same ports, `connection_time_s = 30`, `watchdog_timeout_ms = 500`, `max_loop_freq_hz = 30`.

On the client, `cameras` is only used for its **names** (`_cameras_ft`, `lekiwi_client.py:109`): frames whose name is not in it are dropped. Constructing the config opens no device.

### Construct and connect

```python
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
client = LeKiwiClient(LeKiwiClientConfig(remote_ip="<pi ip>", id="..."))
client.connect()            # blocks up to connect_timeout_s
obs = client.get_observation()
client.disconnect()
```

- `__init__` requires pyzmq (`require_package("pyzmq", extra="lekiwi")`, `lekiwi_client.py:45`).
- `connect()` (`lekiwi_client.py:130–153`): creates a ZMQ context, a **PUSH** socket connected to `tcp://ip:5555` (CONFLATE) and a **PULL** socket connected to `tcp://ip:5556` (RCVHWM 2), then polls up to `connect_timeout_s` for one observation; on timeout raises `DeviceNotConnectedError("Timeout waiting for LeKiwi Host to connect expired.")` (151). **It sends nothing.**
- On that timeout the sockets and context stay open and `disconnect()` refuses to run (decorator `check_if_not_connected`). If the client object stays alive its PULL socket keeps taking round-robin observations from other clients (verified). Our backend closes them itself (`_close_failed_client`).

### Observations

`get_observation()` (`lekiwi_client.py:270–286`) only receives: polls the PULL socket for `polling_timeout_ms`, drains to the newest message (`_poll_and_get_latest_message`, 158–188), parses the multipart message (JSON header + one JPEG per camera), decodes JPEGs with `cv2.imdecode` (207).

Keys (verified): `arm_shoulder_pan.pos`, `arm_shoulder_lift.pos`, `arm_elbow_flex.pos`, `arm_wrist_flex.pos`, `arm_wrist_roll.pos`, `arm_gripper.pos` (float), `x.vel`, `y.vel` (m/s), `theta.vel` (deg/s) (float), `observation.state` (float32 vector of those 9), and `front`, `wrist`: `numpy.uint8` arrays `(H, W, 3)`.

- Shapes: whatever the host sends. Stock config gives `front` (480, 640, 3) and `wrist` (640, 480, 3) (`observation_features`, verified). Rotation is applied on the Pi, before encoding.
- **Color order is RGB.** Pi cameras default to `color_mode=RGB` (`cameras/opencv/configuration_opencv.py:62`); the host `cv2.imencode`s the RGB array as if BGR (`lekiwi_host.py:109`) and the client `cv2.imdecode`s back, so the swap cancels. Verified: a pure-red RGB frame arrives as `[254, 0, 0]`. Our encoders convert RGB→BGR before `cv2.imencode`.
- A state key missing from the header becomes `0.0` (`observation.get(key, 0.0)`, 217): a zero is not proof of a reading.
- **No new message → cached data, same object.** `_get_data` returns `self.last_frames, self.last_remote_state` (248, 255, 262) and `get_observation` adds frames into that same dict, so the returned dict `is` the previous one. A new message creates a new dict (265). Verified. The backend uses this identity to timestamp only new observations; freshness/age come from it. There is no host timestamp in the message.

### Sending, the only path

`send_action()` (324–349) is the only method that writes to a socket (`zmq_cmd_socket.send_string`, 342). `lekiwi_control` never calls it: `RealLeKiwiBackend.send_action` raises `ReadOnlyError` (HTTP 409). Verified with a fake host: connect + observe + disconnect (and our backend's connect/poll/stop/disconnect) deliver **0** messages to the host command socket.

### Disconnect

`disconnect()` (352–360) closes both sockets and terminates the context. Nothing is sent. Raises if not connected.

### Multiple clients: observations are split

The host **binds** a PUSH socket for observations (`lekiwi_host.py:45–49`, SNDHWM 2) and a PULL socket for commands (41–43, CONFLATE). ZMQ PUSH distributes messages **round-robin** over connected PULL peers. Verified: with two clients connected, a host sending 84 observations delivered 43 to each.

Consequences:
- Running the dashboard (connected to `real`), `scripts/probe_real.py`, `lerobot-record` or a teleop client at the same time **halves** (or worse) each one's observation rate. Recording a dataset while our dashboard is connected would drop frames from the dataset. **Disconnect the dashboard (or select `dummy`) before recording.**
- Commands from several PUSH clients are fair-queued into one PULL with CONFLATE: the host executes whichever arrived last. We never send, so we do not interfere with a teleop/record session's commands.

### Host behavior relevant to safety (`lekiwi_host.py`)

- **Watchdog**: no command for 500 ms → `robot.stop_base()` once (94–99): writes zero wheel velocity. Arm goal positions are unchanged. With only our read-only client connected, the base is therefore stopped ~0.5 s after the host starts, and stays stopped.
- **Host lifetime**: the loop exits after `connection_time_s` (default **30 s**, 79), then `robot.disconnect()` stops the base and, with `disable_torque_on_disconnect=True` (default), **disables arm torque: the arm goes limp**. Start the host with a longer `--host.connection_time_s` for observation sessions and keep the arm in a safe pose.
- Host loop rate ≤ `max_loop_freq_hz` = 30 Hz; when no client is connected it drops observations (`zmq.Again`, 120–121).

### Dependencies and install

- `lerobot==0.7.0` requires **Python ≥ 3.12** and pulls torch, torchvision, numpy, opencv-python-headless, Pillow, draccus, huggingface-hub (wheel METADATA). Importing `lerobot.robots.lekiwi` imports torch (`lerobot_types.py:22`) and takes a few seconds.
- pyzmq comes from extra `pyzmq-dep`; the robot extra is **`lerobot[lekiwi]`** = `feetech` + `pyzmq-dep` (METADATA 144–146). Either works for the client; `lekiwi` is the documented one.
- `lekiwi_control` itself does not depend on lerobot: the import happens only when `real` is configured (availability check) and on Connect.

## How our backend uses it

- Availability of `real`: `real.remote_ip` set (else reason `real.remote_ip not set (configs/local.yaml)`), then `lerobot.robots.lekiwi.lekiwi_client` and `zmq` import (else `lerobot LeKiwi client not importable (...)`). The import probe runs once and is cached.
- Selecting `real` (idle only) resets world-state beliefs (provenance `real: human-verified beliefs`) and does **not** connect. Connect is an explicit button / `POST /api/robot/connect`.
- `connect()` builds and connects the client in a worker thread (502 on failure), then a daemon thread polls `get_observation()` at `polling_hz` and caches the latest new observation with its receive time. `connected` in status/state means: connected **and** last new observation younger than `stale_after_s`.
- Camera endpoints re-encode the cached RGB frame (OpenCV, else Pillow, else 503) with `stream.jpeg_quality` and `stream.max_width`; MJPEG is capped at `stream.max_fps` and only sends new frames.
- **Stop**: `RealLeKiwiBackend.stop()` is a no-op that sends nothing. The software Stop still cancels the queue/mission as usual. Since this app never commands motion, the robot can only be moving because of another client (teleop / record) or the host itself: the real stop is the host watchdog (500 ms after that client stops sending) and the physical power switch. Not an e-stop.
- Mock skills still run in `real` (they have no backend handle; tests assert zero sends across a full mission). `teleop` is allowed (a human drives with a leader arm outside this app). `manual` and `policy` are rejected at enqueue (409) and, if queued earlier in dummy, fail at dispatch.

## Running on Thor

```bash
# on the Pi (stock LeRobot 0.7): keep the host alive longer than the 30 s default
python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=<your_lekiwi_id> --host.connection_time_s=3600

# on Thor
uv venv -p 3.12 .venv312 && source .venv312/bin/activate   # lerobot 0.7 needs Python >= 3.12
uv pip install -e '.[test]' 'lerobot[lekiwi]==0.7.0'
cp configs/local.example.yaml configs/local.yaml           # set real.remote_ip
python scripts/probe_real.py --ip <pi ip> --seconds 10     # standalone; dashboard NOT connected
python -m lekiwi_control                                   # then Env: real → Connect
```

Never run the probe, the dashboard (connected) and `lerobot-record` together; see "Multiple clients".

## Gated base motion (2026-12-06, NOT yet run on the robot)

- **Gate 1, config**: `real.motion.enabled: true` in `configs/local.yaml` (default false). Off → `send_action` raises `ReadOnlyError` and Stop sends nothing, exactly as before.
- **Gate 2, arm per session**: `POST /api/robot/arm` (needs a connected robot with fresh observations including all arm positions). `POST /api/robot/disarm`, Stop, disconnect, a stale observation or any send failure disarm.
- **Base keys only** (`x.vel` m/s forward, `y.vel` m/s left, `theta.vel` deg/s CCW, LeRobot 0.7 units). Arm keys in a request are rejected. Values are clamped to `real.motion.max_*` (PLACEHOLDER creep limits).
- **Arm hold**: `LeKiwi.send_action` (host side) always does `sync_write("Goal_Position", <arm .pos keys>)` before writing wheel velocities, so a base-only action would send an empty arm dict (behaviour of an empty `sync_write` **not verified**). Every base command therefore carries the **last observed arm positions** as goals. Risk: holding the gripper at its *observed* position may slightly **loosen a grasp** (observed < commanded when squeezing an object). Check with an object in the gripper before carrying anything; a fix is to hold the last *commanded* gripper value from the pick skill.
- **Freshness**: observation older than `real.motion.max_obs_age_s` (0.2 s) → command refused and backend disarmed.
- **Odometry gap** (2026-12-07): odometry integrates the reported velocities only across gaps up to `real.odom_max_gap_s` (0.2 s). A longer gap while the base may be moving (velocity reported before/after the gap, or a non-zero command within the host's 0.5 s watchdog) means motion went uncounted: the next command disarms. Seen on the real robot: a 3 Hz link let a 22.8 cm leg drive ~32 cm.
- **Link rate**: arming is refused when the observation rate over 2 s is below `real.min_obs_rate_hz` (25); a second client on `lekiwi_host` or a weak link causes it. `run_mission.py` prints the rate before asking for ARM.
- **Odometry scale**: `real.odom_scale: {x, y, theta}` (true motion / reported motion). Measure with `scripts/real_base_creep_test.py --speed 0.05 --seconds 4` (it asks for the tape values and prints the block for `configs/local.yaml`).
- **Stop**: when armed (or after anything was sent), Stop sends one zero-velocity command (with arm hold) and disarms. The host watchdog (500 ms) and the power switch remain the real stop.
- Classical skills (`scan`, `approach_object`, …) are rejected in `real` unless armed (409).
- Test before use: `scripts/real_base_creep_test.py --ip <pi> --i-am-supervising` (robot on the floor, person at the switch). `--dry-run` uses the fake client.

## Gripper (2026-12-07, dry-run mobility test, NOT yet run on the robot)

- **Gate 3**: `real.motion.gripper_enabled: true` **and** `real.motion.gripper_range: [closed, open]` (LeRobot 0-100 units). Without both, an action with `arm_gripper.pos` is refused (`InvalidInput`). Targets are clamped into the range.
- Only `arm_gripper.pos`. The five other joints keep the observed-hold rule.
- **Gripper hold**: after a gripper command, every base command carries the last **commanded** gripper value instead of the observed one (fixes the "observed hold may loosen a grasp" risk above). Arming resets it (observed hold until the first gripper command).
- Recorded range on our robot (`jjjff/lekiwi-all` `meta/stats.json`): commanded 0-100, observed 1.2 (closed) to 96.9 (open). Check on the robot before relying on it.

## Whole arm (VLA runs and arm poses, NOT yet run on the robot)

- **Gate 4**: `real.motion.arm_enabled: true`. Without it, any arm key other than the gripper is refused (`InvalidInput`).
- Every joint target is limited to `real.motion.arm_max_step_deg` (default 15) from the joint's **observed** position, per command: a bad target cannot make the arm jump; the arm moves toward it over several commands. `null` turns the limit off (targets sent as given): the observed position lags 0.1-0.2 s on a ~18 Hz link, so the limit pulls a fast arm back (stutter) and the VLA sees an arm lagging its actions far more than in its training data (2026-12-09).
- Gripper with gate 4: clamped to `gripper_range` if set, else 0-100.
- **Arm hold**: after an arm command, base commands carry the last **commanded** joints (not the observed ones, which sag). Arming resets this.
- Used by `arm_pose` (home / carry) and the VLA skills (`script.policy: smolvla`). The VLA's base keys are dropped: the base is forced to zero during a VLA run.

## Unknown / to verify on the robot

- Gated base motion: direction signs, odometry from reported velocities vs tape measure, watchdog stop, gripper hold while driving.

- Actual camera shapes and rates over the lab Wi-Fi/LAN (stock config says front 480×640, wrist 640×480).
- Observation rate actually achieved by the Pi (host loop ≤ 30 Hz; camera + bus reads may be slower).
- torch wheel for Thor (aarch64, JetPack): lerobot imports torch even for the client. If `pip` cannot provide one, use the JetPack/NVIDIA torch build in that venv.
- Joint units: `use_degrees=True` default on the host (`config_lekiwi.py:60`) → arm `.pos` in degrees (`lekiwi.py:50`), gripper `RANGE_0_100` (`lekiwi.py:60`); confirm on hardware and against the Pi's calibration.
