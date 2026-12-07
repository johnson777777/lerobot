# LeKiwi contest controller (`lekiwi_control`)

Scripted high-level controller for the sorting task: the robot starts at the centre of a ring of
seats (items and three containers, `configs/slots.yaml`), drives to each item, runs the VLA pick,
carries it to its container, runs the VLA place, and returns to the centre. Same code for the
**paraflex simulation** (`../paraflex_sim`, the teammate's MuJoCo scene) and the **real LeKiwi**.

| Mission | What |
|---|---|
| `dry_centre` / `dry_direct` | Mobility test: the route with gripper open/close instead of the VLA. No arm poses, no retries, no success checks. |
| `scripted_centre` / `scripted_direct` | Full run: arm home -> VLA pick -> arm carry -> container -> VLA place, with retries. `centre`: back to the centre after every subtask; `direct`: straight on. |

Docs: `docs/HIGH_LEVEL_CONTROLLER.md` (requirements, route, stop rule), `docs/SAFETY.md`,
`docs/REAL_BACKEND.md` (LeKiwi client, motion gates), `docs/DECISIONS.md`.

## Install (conda, the lerobot env)

```bash
cd ~/lerobot                                   # this repository
git lfs pull --include "examples/lekiwi/paraflex_sim/assets/**"    # sim assets (see ../paraflex_sim/README.md)
conda activate lerobot
pip install -e examples/lekiwi/controller --no-deps     # fastapi, uvicorn, pydantic, pyyaml, numpy: already there
pip install 'mujoco>=4' opencv-python-headless         # simulation only: the scene needs MuJoCo 4
cd examples/lekiwi/controller
python -m pytest -q                                      # fast tests (no robot, no sim)
MUJOCO_GL=egl python -m pytest -q -m slow                # + two missions in the paraflex sim (~2 min)
```

## Simulation (paraflex)

```bash
cd examples/lekiwi/controller
export MUJOCO_GL=egl                                     # WSL: also MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
# CLI: one mission, every step printed, video of the overview camera
python scripts/run_mission.py --env paraflex --mission dry_centre --items screw_1
python scripts/run_mission.py --env paraflex --mission scripted_direct --video outputs/sim.mp4
# dashboard: http://127.0.0.1:8000 -> Environment paraflex (starts the sim, ~10 s) -> Controller script -> mission -> Start
python -m lekiwi_control
```

The sim uses the mock VLA (`script.policy: mock`): an arm trajectory toward the object, which is
attached if the gripper gets close enough. It tests the controller, **not** the policy and not the
real robot. `competition mode` on = ground-truth verification of every step; off = you press
Pass/Fail after every step. `POST /api/sim/reset` puts the objects back.

## Real robot

1. On the Pi (as in the team's `Note.md`): `python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=<id> --host.connection_time_s=3600 --robot.cameras=...`
   The host serves **one** client: close teleop / record first.
2. On the workstation: `cp configs/local.example.yaml configs/local.yaml`, set `real.remote_ip`, and the gates you need
   (dry run: `motion.enabled`, `gripper_enabled`, `gripper_range`; VLA runs: also `arm_enabled`).
3. Mark the seats on the table as in your seat table (`configs/slots_test.yaml` for the first dry run). Robot on the
   centre spot, **facing seat heading 0**. A person at the power switch.
4. Run:
   ```bash
   python scripts/run_mission.py --env real --mission dry_centre --slots configs/slots_test.yaml --items blue_marker,screw_1 --arm
   # or the dashboard: Environment real -> Connect -> Arm -> Controller script -> dry_centre -> Start
   ```
   `--step` (CLI) / competition mode off (dashboard): Pass/Fail after every step. Ctrl+C / Stop stops the base and disarms.

View alignment (`script.align`, `--align`): before every pick, with the arm at home, the wrist camera finds the
item (OWLv2, `perception/owl_detector.py`) and the base turns / drives a few cm so the item sits where it sat at the
start of the real demonstrations (targets measured on all 305 `jjjff/lekiwi-all` episodes:
`scripts/align_targets_from_dataset.py`; camera model from the calibrated paraflex sim). Not found = no move. It moves
only when the item is more than `tol_m` (6 cm) from that spot: in the demos the item starts 4-5 cm from it, 75 %
within 6-7 cm, so smaller errors are left to the VLA. Place alignment (front camera, container rim) exists but is off
by default (`stages: [pick]`) and unverified: the rim sits barely below the front camera, so 1 deg of pitch moves its
range estimate by 6-7 cm. Checked in sim only (ground truth: tools 2.9-4.4 cm off before, 0.4-1.5 cm after); not run
on the robot yet. Code: `navigation/align.py`, `skills/align.py`.

### Real robot with SmolVLA and view alignment

1. Pi: the host exactly as in the team's `Note.md` (both cameras 640x480, `rotation: 0`: the alignment's camera model
   and targets are for those frames; another shape is refused, no move), `--host.connection_time_s=3600`.
2. Workstation `configs/local.yaml`:
   ```yaml
   real:
     remote_ip: <pi ip>
     motion: {enabled: true, gripper_enabled: true, gripper_range: [2, 60], arm_enabled: true}
   script:
     policy: smolvla          # script.smolvla.path / subfolder: the checkpoint
     align: {enabled: true}   # wrist-camera alignment before every pick (OWLv2, ~600 MB download on first use)
   ```
3. First run: one item, step by step, both cameras recorded:
   ```bash
   python scripts/run_mission.py --env real --mission scripted_direct --slots configs/slots_contest.yaml \
       --items blue_marker --align --step --arm --video logs/real1.mp4 --camera front,wrist
   ```
   Check `logs/align/*.jpg` (one per look: every box, the chosen one in green, the target cross; colours swapped =
   flip `script.align.real_frames_bgr`) and the `align:` lines: `err_m` must shrink from round 1 to round 2.
4. Detection boxes on the recording: `python scripts/overlay_detections.py logs/real1` -> `logs/real1_detections.mp4`.
5. Contest: `--mission contest --slots configs/slots_contest.yaml --align --arm --video logs/contest.mp4 --camera front,wrist`.

VLA on the robot: `script.policy: smolvla` (+ `real.motion.arm_enabled`). Loads `script.smolvla.path` in-process
(as `../paraflex_sim/eval_smolvla.py`); **not run yet**.

## Layout

```
configs/   default.yaml, skills.yaml, missions.yaml, slots.yaml (seats), slots_test.yaml, categories.yaml (exact VLA sentences)
scripts/   run_mission.py (CLI), probe_real.py (read-only check), real_base_creep_test.py
src/lekiwi_control/
  controllers/script_controller.py   the route
  skills/        go_to_slot / return_to_centre (navigation/), arm_pose, gripper, pick / place (vla.py, smolvla.py)
  backends/      dummy, paraflex (+ paraflex_tools: mock VLA, verifier), real (LeKiwi client, gates)
  core/          config, executor queue, registry, runtime, events
  api/ web/      FastAPI + dashboard (no build step)
```

Seat positions, creep limits and stop-rule timings are placeholders until measured on the contest table.
