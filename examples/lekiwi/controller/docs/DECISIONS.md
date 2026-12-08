# Decisions (condensed)

Newest first. Status: **confirmed** (team) or *provisional* (implementation choice, open to change). The full history before this package lives in the team's original controller repository.

| Date | Decision | Why |
|---|---|---|
| 2026-12-07 | **Controller moved into this repository** as `examples/lekiwi/controller` (package `lekiwi_control`), on the teammate's `lekiwi-paraflex-sim` branch. Kept: dashboard + CLI, executor queue, script controller, keep-in circle, detector interface + overlay, real backend gates. Dropped: 2D sim, table-world prototype, the earlier MuJoCo (Ekumen) scene, scan/servo approach, stop rules, behaviour-tree controller. Missions: `scripted_centre/direct`, `dry_centre/direct`. | One `git pull` on the workstation that drives the robot; one simulator for the team. |
| 2026-12-07 | **Simulator = the teammate's paraflex MuJoCo scene** (`../paraflex_sim`, `arena_final.yaml`), environment `paraflex`: objects moved onto the seats of `configs/slots.yaml` (ring around the start spot), robot at the centre facing seat heading 0. Real LeKiwi client keys and units in and out. | Same arm, gripper, cameras and units as the real set; the VLA runs unchanged. |
| 2026-12-07 | **Objects on a ring** around the start spot (team). The arena config of the sim keeps its own layout (objects along the walls); the controller moves them onto the seats. | Team answer. *Open*: the arena note puts objects along the walls; confirm which the contest uses. |
| 2026-12-07 | **Arm poses**: home = the real rest pose (teammate's `arm_start`), carry = the teammate's `TRAVEL_POSE`. | Team answer ("yes, yes"). |
| 2026-12-07 | **Pick distances per category** (robot centre to seat): screws 0.246, markers 0.262, tools 0.277 m (median gripper point of the real grasps, teammate's `arena.py`); containers 0.35 m (Isaac place-ready pose). | Measured from the real set, replaces the 0.33 m placeholder. |
| 2026-12-07 | **Dry run** missions: the scripted route with gripper open/close instead of the VLA; no stop rule, no retries, no success checks. On the real robot in competition mode, steps pass on the skill report (no ground truth). | Mobility test first (team). |
| 2026-12-07 | *(Provisional)* **Real arm gate 4** (`real.motion.arm_enabled`, per-command step limit `arm_max_step_deg`); base commands hold the last commanded arm goal. | VLA runs and arm poses on the real robot; a bad target cannot make the arm jump. |
| 2026-12-09 | `real.motion.arm_max_step_deg` may be `null` (no step limit); the operator turned it off in local.yaml and opened `gripper_range` to [0, 100]. | pi0.5 on the real arm: the limit, measured from an observation 0.1-0.2 s old, made the arm stutter and lag its targets 2-3x more than in the training data (VLA re-grasped mid-run). The stale-observation disarm stays. |
| 2026-12-09 | `real.safety: false` turns every runtime check off (step and speed clamps, gripper range, keep-in fence, stale-link and odometry-gap disarm, NaN checks); the VLA runs through lerobot's own RTC engine (`create_inference_engine`) and each action goes to the robot as given. Default stays `true`. | Operator's choice: raw pi0.5 behaviour, tuned only with its native knobs (execution horizon, guidance weight, queue threshold, fps, denoise steps). |
| 2026-12-07 | *(Provisional)* **SmolVLA in-process** (`script.policy: smolvla`), loaded as the teammate's `eval_smolvla.py` (its saved preprocessor maps front/wrist to camera1/camera2). The controller owns the single LeKiwi connection. Not run yet. | The host serves one client. |
| 2026-12-07 | **Scripted controller** (`docs/HIGH_LEVEL_CONTROLLER.md` §7): fixed route over the seat table; arm home before every VLA call, carry after; VLA ends by the stop rule (arm back home and still); retries while time allows; release as last resort. | Team request. |
| 2026-12-06 | **Fixed seats** (`configs/slots.yaml`): items and containers on marked seats, headings from the start direction, distances from the start spot; containers farther out than items. | Needs no detector; easy to debug. |
| 2026-12-06 | **Camera rule**: the base turns and drives forward; it backs up only along the line it just drove. | The front camera only sees forward. |
| 2026-12-06 | **Keep-in circle** (odometry) instead of tape detection. | Simple, no perception needed. |
| 2026-12-06 | **Gated real motion** (`real.motion.enabled` + Arm in the session; creep limits; stale observations disarm; Stop disarms). | Default safe. |
| 2026-12-05 | **Rule-based control**, no LLM chooses skills. | Fixed loop: fast, testable. |

## Open

- Contest layout: ring (team answer) vs objects along the walls (arena note). Measure the seats on the contest table.
- Seat names follow the teammate's tasks (`tool_phillips`, `tool_slotted`, `tool_cutter`); which contest item is the "big" / "small" screwdriver is to confirm.
- Real values to check: creep limits, odometry vs tape measure, VLA stop-rule timings on real episode ends, gripper reading when holding a screw.
- SmolVLA checkpoint to use on contest day (default: the teammate's eval default `jjjff/smolvla_paraflex_unfrozen`).
