# High-level controller: team requirements and design notes (2026-12-06)

Status: **scripted version implemented** (section 7: paraflex simulation with a mock VLA; section 8: real-robot dry run). Code: `src/lekiwi_control/controllers/script_controller.py`. Decision log: `docs/DECISIONS.md`. Sections 1-6 are the requirements and notes of 2026-12-06/07 as recorded then (mission and file names in them may predate this package).

Sections 1–4 record what the team stated (source: team lead, 2026-12-06). Section 5 is the assistant's proposals; section 6 lists open questions. Keep them apart: proposals become decisions only when the team agrees.

## 1. Context

- **Contest task**: sort items on a 180 cm × 180 cm table into three containers. LeKiwi (omni base, SO-ARM100-type arm with Paraflex gripper), front and wrist cameras only.
- **Instruction set** (VLA language instructions, word for word; also in `configs/categories.yaml`):

  | category | pick instruction | place instruction | container |
  |---|---|---|---|
  | screws | Grab the screw | Place the screw in the green box | green box |
  | tools | Pick up the tool | Place the tool in the blue box | blue box |
  | markers | Grasp the marker | Place the marker in the white bin | white bin |

- **Items** (as listed by the team for the seat layout; confirm): big screwdriver, small screwdriver, box cutter (tools); blue marker, red marker (markers); 1–2 screws (screws). Containers: white bin, green box, blue box.
- **Dataset**: Hugging Face `jjjff/lekiwi-all` (LeRobot v3.0, `lekiwi_client`, 121 episodes, 38 120 frames, 30 fps). Its 6 tasks are exactly the 6 sentences above. Features: `action` float32[9], `observation.state` float32[9] (6 arm + 3 base), `observation.images.front` and `observation.images.wrist` (480×640×3 video).
- **Team split**: a teammate owns the **detector** (Grounding DINO), delivered through the interface in `perception/detector.py` (`make_detector(vocabulary, **args)` → `.detect(rgb_uint8_frame)` → `[{label, box: [u0,v0,u1,v1] normalized, score}]`). We own the **high-level controller** for the whole system.

## 2. Arm-pose protocol around the VLA (team decision)

1. **Home pose**: the VLA is assumed to **start and end at the home pose** for every instruction.
2. **After each VLA execution**: the controller moves the arm to a **carry pose** with the **wrist lifted parallel to the ground**, **gripper closed** to keep the item in hand. Reason: at the home pose the arm blocks the middle of the front camera, so the detector cannot see the containers while driving.
3. **Right before each VLA execution** (base already next to the item/container): the controller moves the arm back to the **home pose**, then gives the instruction.
4. Proposed **VLA stop condition** (team idea): stop the VLA when the arm has been **still at the home pose (within a tolerance) for 2–3 s**.

## 3. Base-motion rule (team requirement)

- The base should **only move where the front camera is looking** (no blind motion), to avoid driving off the table.
- At the end of the run the robot **returns to the centre of the table**.

## 4. Two controller versions

### 4a. Scripted version (first)

- Input: the **task order** and a **scripted route** for this demo (file format to be designed: JSON/YAML), giving how the base moves (rotations, straight moves) and where it stops.
- Following the task order, the controller calls the VLA with each instruction in turn.
- The controller also handles the arm protocol (§2): carry pose while driving, home pose right before the VLA.
- At the end of the script the robot drives to the centre of the table.
- If detection exists but is not reliable enough to act on, **show the detection boxes on the dashboard only** (demo), with no decisions based on them.
- **Easy calibration on competition day** is a hard requirement: the route must be quick to adjust and re-test.

### 4b. Detection-driven version (after the scripted one)

- At start, the robot goes to the **nearest interactable object in sight** (not a container); it may spin around a bit and take the first item detected.
- The detector gives an **open-vocabulary object label/ID**; a **hand-written (or learned) classifier** maps it to a class (tool, marker, screw). In our code this is `CategoryMap` (`configs/categories.yaml`).
- Dashboard: **box each object and show its ID and type**.
- The controller moves the base **beside the object**, then gives the VLA the instruction for its type. The rest is shared with the scripted version (§2).
- Under consideration: **big ArUco tags behind each container**.
- Open: the robot does not know whether all objects were handled; maybe a sweeping-robot-like behaviour.
- Concern: **screws are hard to detect from far away**; is wrist-camera detection a workaround?

## 5. Assistant's proposals (for discussion, not decided)

### 5.1 VLA stop condition
The "still at home for 2–3 s" rule is good as the main signal, but needs guards:
- **Arming**: the arm *starts* at home (§2.3), so the rule would fire at once. Only arm the rule after the arm has **left** the home region (joint distance above a threshold), and/or after a minimum run time.
- **Timeout** per instruction (e.g. 30–60 s, from the longest demo episode length): the VLA may never return home. On timeout: stop the VLA, move to carry pose, treat the step as failed.
- **Home pose and tolerance from data, not guessed**: take `observation.state` at the first and last frames of every episode of `jjjff/lekiwi-all`; the mean is the home pose, the spread gives the tolerance per joint.
- **Free grasp check**: after a pick, the gripper's position tells whether something is in hand (closed fully = missed, stopped partway = holding). After a place, it should be open. This gives retry/skip decisions without extra sensors.
- **Base frozen during the VLA**: the dataset's actions have 9 dimensions (6 arm + 3 base velocities); the controller should send zero base velocity while the VLA runs, whatever the policy outputs (log them).
- **Gripper "close to keep things"**: command a little tighter than the observed closed position, not fully closed, so the servo does not stall and overheat while carrying for minutes.

### 5.2 Base motion that respects "only where the camera looks"
- Allowed: turning in place; driving **forward** (into the camera view); driving **backward only along the path just driven forward** (that floor was just seen and crossed).
- Not allowed: sideways moves; backward moves into unseen space. The current `return_to_centre` drives sideways/backward and would be replaced by "turn to face the centre, drive forward".

### 5.3 Scripted route = seats + task order
- The v1 seat mode (`configs/slots.yaml`) already is a scripted route: each step is "turn to the seat, drive to the standoff, run the VLA, back out, go to the container's seat". Positions are **absolute** (from the start pose), so changing one seat changes only that seat.
- Proposed route file: a **seat table** (where things are) plus a **task order** (which seat, which instruction), instead of a raw list of turn/drive commands (where every change shifts everything after it).
- **Teach mode** for competition day: drive with the keyboard to where a seat's pick should start, press a key, the pose is saved into the seat table. Plus "run this step only" on the dashboard.

### 5.4 Detection-driven version
- "Nearest object" without depth: the lowest box bottom edge in the image (farther objects sit higher in the image).
- Grounding DINO gives labels, not persistent IDs: object IDs come from our association by label and bearing (`CircleMemory`), or a tracker.
- **Knowing when done**: if the number of items is known, stop at that count; otherwise stop after a full 360° scan from the centre finds no item. A sweeping pattern is not needed on a 180 cm table.
- **ArUco behind containers**: cheap and reliable (OpenCV, known size gives distance), if the rules allow it. Containers are large and coloured, so the detector may be enough; tags are a fallback.
- **Small screws far away**: (a) detect on zoomed crops of the table area of the image (tiling) rather than the whole frame; (b) drive closer first: items sit in a known ring, so scan from partway out; (c) final alignment with the **wrist camera** when close; (d) by elimination: a small unknown object in the item ring is probably a screw; (e) put screws on a contrasting mat or known seat.

## 5b. Team answers (2026-12-07)

- **VLA stop rule** (§5.1 incl. arming, timeout, home pose from the dataset): agreed.
- **Architecture**: the Pi only runs the stock LeKiwi host (sends camera frames + robot state, receives actions). Everything else (controller, SmolVLA, detector) runs on the lab workstation (RTX 5070 Ti) during development and on **Thor** on contest day.
- **Base during the VLA**: forced to zero.
- **Gripper while carrying**: hold the current (observed) value; check on the robot whether the item slips (then add a small offset toward closed).
- **Base-motion rule**: turning in place is allowed; forward into the camera view; backward only along the path just driven.
- **Scripted version comes in two variants**: (a) return to the centre after each subtask; (b) go straight to the next target.
- **Arm sequence**: the arm goes to the home pose before **every** VLA call (pick and place) and to the carry pose after every VLA call.
- **Carry pose** (joint values to be measured): second joint from the base lifts the upper arm **vertical**, third joint bends so the **rest of the arm is horizontal**.
- **Route design**: seat table + task order + teach mode: agreed.
- **Done condition (detection version)**: fixed item count. A "360° scan found nothing" stop is risky because far screws may be missed.
- **VLA**: SmolVLA now (maybe pi0.5 later).
- **Contest**: item positions are **fixed by the team**; item count known; **10 min** time limit; tasks designed by the team, judged on **creativeness** (no per-item scoring). ArUco tags allowed, but may look less impressive.

- **Container heights**: white bin ~10 cm, green and blue box ~5 cm. The carry pose (forearm horizontal at roughly 30 cm, sim estimate) clears them when turning.
- **VLA checkpoint**: `Maxwell-HSU/lekiwi-paraflex-smolvla-cotrain` (teammate's; checkpoints `checkpoint-020000` … `checkpoint-040000`). **Do not run the VLA yet** (teammate is using it). From `checkpoint-022500/config.json` (read only): `type: smolvla`; inputs `observation.state` **[6]** (arm only, the robot reports 9) and **three** cameras `observation.images.camera1/2/3` [3, 256, 256]; output `action` [9]; `chunk_size` 50, `n_action_steps` 50; VLM `SmolVLM2-500M-Video-Instruct`. To ask the teammate: which robot camera feeds camera1/2/3 (the robot has two), which checkpoint to use.

## 5c. Recognising failures (proposal)

| step | failure signal | reaction |
|---|---|---|
| turn / drive | odometry does not converge, timeout, stale observation, keep-in boundary | stop base, back out along the path, retry the move once, else skip the item |
| VLA run | no "still at home" within the timeout; or arm still **away** from home for several seconds (stuck) | stop the VLA, carry pose, count as failed |
| pick | gripper position after the VLA: **at the empty-closed value = missed**; clearly more open = holding | missed: back out, re-approach, retry once, else skip |
| carry | gripper closes further while driving = item dropped | stop, carry on with the next item (the dropped item is skipped) |
| place | gripper **open** after the VLA = released (does **not** prove it landed in the container) | not open: retry once; open: success |
| place (with detection) | an item box appears on the table next to the container after the place | count as dropped outside |
| pick (with detection) | after backing out, the item is still on its seat | count as missed even if the gripper looked full |

Calibrate on the robot: the gripper's empty-closed value, and its value when closed on each item. A screw is thin, so "holding a screw" vs "empty" may differ by only a few servo units; if too close, confirm screw picks with the wrist camera.

## 5d. Small screws in the detection version (proposal)

At the pick distance (~33 cm) the front camera (640×480, ~100° wide, PROVISIONAL) covers ~0.8 m across, about 1.2 mm per pixel: a 4 cm screw is ~30 px long and a few px wide, hard for an open-vocabulary detector even close by, and half that from the far side of the ring. So the detection version should **not depend on seeing screws in the front camera**: drive to the screw's seat (positions are fixed), then confirm and fine-align with the **wrist camera** at the home pose (close and looking down), and/or run the detector on a zoomed crop of the seat's image region.

## 7. Implementation status: scripted version (paraflex simulation, mock VLA)

Missions `scripted_centre` and `scripted_direct` (`controllers/script_controller.py`). Per item in `script.order` (default: seat-table order):

1. `go_to_slot(item)`: face the seat from where odometry says the robot is, drive to the category's pick distance (`standoff_by_category` in the seat table: screws 0.246, markers 0.262, tools 0.277 m; containers 0.35 m: the teammate's real-grasp medians, `paraflex_sim/arena.py`)
2. `arm_pose(home, gripper=pose)`, `pick` (VLA), `arm_pose(carry, gripper=hold)`
3. pick failed: `return_to_centre(mode=forward)`, retry (`pick_retries`, only if >= `min_time_for_retry_s` left), else skip the item (retried in a later round, `task.max_skips`)
4. centre variant: back to the centre
5. `go_to_slot(container seat)`, `arm_pose(home, gripper=hold)`, `place` (VLA), `arm_pose(carry, close` on success / `hold` on failure`)`
6. place failed: retry (`place_retries`); still failing: `place(release=true)` opens the gripper where it is, item given up
7. centre variant: back to the centre. End: back to the centre.

Arm poses (`core/config.py::ARM_POSES`, real-calibration degrees): `home` = the real rest pose (the teammate's `paraflex.yaml` `arm_start`, median of the real set; the demos start and end there), `carry` = the teammate's `nav_box.TRAVEL_POSE` (elbow and wrist folded up: the gripper leaves the front image while driving).

Base motion follows the camera rule: turns, forward drives, and backward only along the line just driven (`return_to_centre(mode=forward)`: retrace if on that line, else face the centre and drive forward).

VLA stop rule (`skills/vla.py::VlaStopRule`, config `script.vla`): armed once any non-gripper joint is `leave_home_deg` from home; done (`home`) when armed, after `min_run_s`, within `home_tol_deg` of home and slower than `still_deg_s` for `still_s`; `stuck` when armed, away and still for `stuck_s`; `idle` when never armed and still for `stuck_s`; `timeout` at `timeout_s`. Pick success = gripper reading above `gripper_empty_max` (4: rest reads 2.0, the real cube 7.3-8.6). All values are placeholders until checked on real episode ends.

VLA runners (`script.policy`): `mock` (paraflex only, `backends/paraflex_tools.py::MockVla`: timed trajectory home -> above -> object -> home with poses from a forward-kinematics search toward the object's actual position; the object is attached if within `paraflex.grasp_radius_m` of the gripper point; on place it drops into the container if the gripper point is within `paraflex.place_radius_m`; **not evidence of anything on the real robot**) and `smolvla` (`skills/smolvla.py`: in-process lerobot, loading as `paraflex_sim/eval_smolvla.py`; chunks played back by time at 30 fps; **not run yet**).

Sim result (paraflex `arena_final` scene with the objects moved onto `configs/slots.yaml`, no seat noise, mock VLA, 2026-12-07): `scripted_direct` sorted 7/7 in 249 s of sim time; every one of 60 steps passed the ground-truth verifier (seat standoff within 6 mm and 2.1 deg; objects 0-31 mm from the container centre); end 1 cm from the start spot. `dry_centre` (one item) 21 s.

Not done: SmolVLA on the robot (needs `real.motion.arm_enabled`), measured seat positions of the contest table, teach mode / "run one step" on the dashboard, the detection version.

## 8. Real-robot dry run (mobility test)

Missions `dry_centre` / `dry_direct`: the scripted route; at every item seat and container seat the gripper opens and closes (`gripper(cycle)`) instead of the VLA. No arm poses, no stop rule, no retries, no success checks; a seat that cannot be reached is logged and skipped. Ends at the centre. Seats: `configs/slots_test.yaml` (10 seats on a 0.49 m ring) or your own table. How to run: `README.md` ("Real robot").

## 6. Open questions

See the discussion in the session of 2026-12-06; answers go here as they come.

1. Which VLA (GR00T as in `policy-runner.md`, SmolVLA, pi0?), where does it run (Thor, lab server), and how is it launched today (own script or `lerobot-record` with a policy)? The LeKiwi host serves **one** client: the controller and the VLA cannot both connect, so the controller must own the connection and run or relay the policy.
2. Did the demos move the base? (The action has base dimensions.)
3. Carry pose joint values: measure on the robot (teleop to the pose, read `observation.state`).
4. Retry policy when a pick or place fails: how many tries, then skip?
5. Item count known in advance? Fixed positions (seats) in the contest, or placed by the judges?
6. Contest time limit and scoring (partial credit per item?).
7. Are ArUco tags allowed?
