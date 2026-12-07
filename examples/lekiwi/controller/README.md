# LeKiwi contest controller (`lekiwi_control`)

Scripted high-level controller for the sorting task: the robot starts at the centre of a ring of
seats (items and three containers, `configs/slots.yaml`), drives to each item, runs the VLA pick,
carries it to its container, runs the VLA place, and returns to the centre. Same code for the
**paraflex simulation** (`../paraflex_sim`, the teammate's MuJoCo scene) and the **real LeKiwi**.

| Mission | What |
|---|---|
| `dry_centre` / `dry_direct` | Mobility test: the route with gripper open/close instead of the VLA. No arm poses, no retries, no success checks. |
| `scripted_centre` / `scripted_direct` | Full run: arm home -> VLA pick -> arm carry -> container -> VLA place, with retries. `centre`: back to the centre after every subtask; `direct`: straight on. |
| `cap_sort` (controller `cap`) | Code-as-policy: a language model writes one short program per turn with `move_forward`, `rotate`, `detect_obs`, `inference_vla` (6 exact sentences, guarded) and memory. `docs/CAP.md`. Milestone 1: scripted model, oracle detector in dummy / paraflex. |

Docs: **`docs/CONTEST_DAY.md` (Thor setup to the contest demo, step by step)**, `docs/HIGH_LEVEL_CONTROLLER.md` (requirements, route, stop rule), `docs/CAP.md` (code-as-policy), `docs/SAFETY.md`,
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

Code-as-policy, offline with scripted replies (`docs/CAP.md` for an OpenRouter model):

```bash
python scripts/run_mission.py --env paraflex --mission cap_sort --llm fake --replies configs/cap/fake_replies_example.yaml
```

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

VLA on the robot: `script.policy: smolvla` (+ `real.motion.arm_enabled`). Loads `script.smolvla.path` in-process
(as `../paraflex_sim/eval_smolvla.py`); **not run yet**.

## Layout

```
configs/   default.yaml, skills.yaml, missions.yaml, slots.yaml (seats), slots_test.yaml, categories.yaml (exact VLA sentences)
scripts/   run_mission.py (CLI), probe_real.py (read-only check), real_base_creep_test.py
src/lekiwi_control/
  controllers/script_controller.py   the route
  controllers/cap_controller.py      code-as-policy turn loop (cap/: tools + API doc, sandbox, LLM, prompts, memory)
  skills/        go_to_slot / return_to_centre (navigation/), arm_pose, gripper, pick / place (vla.py, smolvla.py)
  backends/      dummy, paraflex (+ paraflex_tools: mock VLA, verifier), real (LeKiwi client, gates)
  core/          config, executor queue, registry, runtime, events
  api/ web/      FastAPI + dashboard (no build step)
```

Seat positions, creep limits and stop-rule timings are placeholders until measured on the contest table.
