# LeKiwi demo v1.2.0 — servo mission (OWL + pi0.5), how to run

Tag `lekiwi-demo-v1.2.0` (branch `fork/lekiwi-paraflex-sim`, commit `dd6329d23`), checked out in the worktree
`~/lerobot-servo`. The robot finds items (OWLv2 on the front and wrist cameras), grabs them with pi0.5, drives
to the item's box, places it, and repeats until the field is empty. Claude Haiku checks every grab and place.

## One-time setup (already done on this Thor)

- Worktree: `git worktree add ~/lerobot-servo fork/lekiwi-paraflex-sim` (git-lfs is not installed, which is
  fine: the servo mission does not need the LFS files; `git status` in the worktree errors because of the LFS hook).
- Conda env `lerobot`: `pip install ultralytics anthropic`. ultralytics pulls in `opencv-python`, which
  replaces the env's cv2: afterwards run `pip uninstall -y opencv-python` and
  `pip install --force-reinstall --no-deps opencv-python-headless==4.13.0.92`.
- Model: `Maxwell-HSU/lekiwi-comp-pi05`, `checkpoint-007000` (9.35 GB), in the HF cache:
  `/home/nvidia/.cache/huggingface/hub/models--Maxwell-HSU--lekiwi-comp-pi05/snapshots/df0a9486f7de97bf424146294536690bcdc9ff3f/checkpoint-007000`
- `configs/local.yaml` (gitignored):

```yaml
real:
  remote_ip: 192.168.1.118
  odom_max_gap_s: 0.6
  motion:
    enabled: true
    gripper_enabled: true
    gripper_range: [0, 100]
    arm_enabled: true
    max_obs_age_s: 4.0   # see "Stale observations" below
```

## Before the demo

1. **Check `max_obs_age_s` is 4.0** (it is 0.6 until someone changes it):

   ```bash
   cd ~/lerobot-servo/examples/lekiwi/controller
   sed -i 's/max_obs_age_s: 0.6 /max_obs_age_s: 4.0 /' configs/local.yaml
   grep max_obs_age_s configs/local.yaml      # must say 4.0
   ```

2. **Restart the host on the Pi right before the demo** (it exits 1 hour after it starts: `connection_time_s=3600`;
   use 7200 if unsure of the timing):

   ```bash
   ssh robot@192.168.1.118
   python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600 --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}'
   ```

3. Put the LeKiwi **at the arena centre** (the odometry origin it returns to), arm in the rest pose.
4. Nothing else connected to the Pi's host (teleop, record, rollout, probe); router close to the robot.

## Run

```bash
conda activate lerobot
cd ~/lerobot-servo/examples/lekiwi/controller

# optional read-only check, nothing moves: link rate (want ~30 Hz), what OWL sees
python scripts/run_servo.py --check

# the demo
export ANTHROPIC_API_KEY=<your key>
python scripts/run_servo.py --arm --time-limit 1200 --policy /home/nvidia/.cache/huggingface/hub/models--Maxwell-HSU--lekiwi-comp-pi05/snapshots/df0a9486f7de97bf424146294536690bcdc9ff3f/checkpoint-007000 --video --gui --dashboard --judge haiku --judge-usd 1
```

- Type `ARM` when asked. Ctrl+C stops. Hand near the power switch.
- Dashboard: http://localhost:8765 (this machine only): cameras, map, stats, Claude's verdicts, events.
- Add `--step` for a rehearsal (Enter before every phase). Without a Claude key, drop `--judge haiku --judge-usd 1`.
- Logs, annotated looks and mp4s: `logs/servo/<time>/`. Detections on a recording:
  `python scripts/overlay_servo.py logs/servo/<time>/video`.

## Rounds (keep the model loaded)

When a round ends (field empty, time limit, or a stop), the robot disarms and the program asks for the next round.
Reset the field, put the robot at the arena centre, type `ARM`: a fresh round starts in seconds (new map, stats and
odometry origin; checkpoint, VLA engine, detector, dashboard and recording stay loaded). Anything else quits, and the
next start loads the checkpoint again (~3 min). `--time-limit` is per round.

The VLA engine is built once at start-up and reused: every grab / place resets the policy, its processors and the
action queue and sets the new task (start ~0 s instead of ~2.5 s).

## Carry pose

After a grab the arm turns `shoulder_pan` by `--carry-pan` degrees (default 30, `carry_pan_deg` in
`servo/config.py`; negative = the other side, 0 = off) while driving to the box, so the held item does not block the
front camera, and swings back to home before the place. First run with `--step` to check the side and clearance.

## What can end the run

| Cause | When | What to do |
|---|---|---|
| Stale observations (disarm) | No observation newer than `max_obs_age_s` when a command is sent | `max_obs_age_s: 4.0` (see below) |
| Pi host exits | 1 hour after the host started | Restart the host just before the demo |
| Time limit | 600 s by default (`servo.yaml`) | `--time-limit 1200` |
| Arming refused | Link below 25 Hz at `ARM` | Restart the host, router closer, no other client |
| 3 errors in a row | Motion / arm errors on 3 items in a row (`MAX_ERRORS_IN_ROW`) | A real fault: check the robot |
| Field empty | Nothing left to sort | Normal end |
| Claude judge fails | No network / bad key / spend cap | Not fatal: falls back to gripper + OWL |

### Stale observations: why 4.0 s

Run `20261209_093340` (3 sorted, 0 failed places) stopped on "observations stale (1.77 s): disarmed". The
recording shows a ~3 s observation gap starting 0.3 s after **every** pi0.5 VLA start, and no gaps elsewhere:

| VLA start (s) | 12.8 | 52.3 | 97.5 | 137.4 | 196.7 | 237.4 | 298.9 |
|---|---|---|---|---|---|---|---|
| gap start (s) | 13.1 | 52.6 | 97.8 | 137.7 | 197.0 | 237.7 | 299.2 |
| gap (s) | 2.7 | 2.8 | 3.0 | 3.2 | 3.1 | 3.0 | 1.3 |

Probably pi0.5's first chunk starves the observation thread (not proven). The robot only disarms if a command
goes out during the gap, so it can happen at any VLA start. With 4.0 s the speed limits, the 15° arm step limit
and the disarm on a gap while the base moves (`odom_max_gap_s: 0.6`) stay on; a really dead link disarms after
4 s instead of 0.6 s. The team's setting (`safety: false`, `arm_max_step_deg: null` in Note.md) turns all
checks off instead.
