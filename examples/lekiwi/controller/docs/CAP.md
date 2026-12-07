# Code-as-policy (CaP) controller

Controller `cap`, mission `cap_sort`. A language model writes one short Python program per turn;
the program calls the robot's tools; what it printed, its errors, a summary of its tool calls and a
fresh observation are the next turn's input. Built after CaP-X (https://github.com/capgym/cap-x)
and PhysCaP (https://github.com/physcap/physcap): tool docstrings are the API doc, prompts are
plain-text files, the multi-turn reply is a keyword plus code. No visual differencing between turns.

Status: **milestone 1** - runs end to end in the dummy environment and in the paraflex sim with a
*scripted* model (tests/test_cap.py). Not run with a real model yet, not run on the real robot.
The sim/dummy detector is an oracle (ground truth): a pass says nothing about a real detector or model.

## Pieces

| File | What |
|---|---|
| `src/lekiwi_control/cap/tools.py` | `LekiwiTools`: the tools and their docstrings (the API doc the model reads). `api_doc()` renders them, filling numbers from config. |
| `src/lekiwi_control/controllers/cap_controller.py` | The turn loop, the tool implementations, the VLA guard, observation, logging. A `ScriptController` subclass: same queue / stop / time-limit plumbing. |
| `src/lekiwi_control/cap/sandbox.py` | Runs a program in a worker thread: persistent namespace, captured `print`, import allow-list, per-program time limit, stop flag (abort that `except Exception` cannot swallow). |
| `src/lekiwi_control/cap/llm.py` | `ScriptedLlm` (offline), `OpenRouterLlm` (stdlib HTTP, OpenAI chat format), `parse_reply`. |
| `src/lekiwi_control/cap/memory.py` | Structured memory: `progress`, `holding`, `pose`, `last_detections` (tools) + `agent`, `notes` (model). |
| `src/lekiwi_control/cap/prompts.py` | Loads `configs/cap/prompts/` and fills placeholders from the seat table, categories and config. |
| `src/lekiwi_control/cap/world.py` | Dummy 2D world; paraflex ground truth; `oracle_detect`: truth -> image box -> the same projection a real detector's boxes go through. |
| `src/lekiwi_control/cap/geometry.py` | Front camera: image box -> bearing + distance (floor projection of the box bottom + half depth; size check flags disagreement). Sim: from the MuJoCo model; real: `cap.camera`. |
| `scripts/checks/` | Check scripts (free unless named paid). `capture_sim_frames.py`: paraflex frames + ground truth to `outputs/frames/`. |
| `configs/cap/prompts/` | Every prompt as text (see its README). |
| `configs/cap/fake_replies_example.yaml` | Scripted replies for offline runs and tests. |

## Tools (what the model can call)

| Tool | Does | Enforced in code |
|---|---|---|
| `move_forward(distance_m)` | `drive` skill: straight along the heading by odometry | -0.30 .. 1.0 m per call (`cap.max_backward_m` / `max_forward_m`); keep-in circle |
| `rotate(angle_deg)` | `turn` skill: in place, relative | +-180 deg |
| `get_pose()` | odometry pose | |
| `detect_obs(camera="front")` | label, category, kind (item / container), bearing, distance, conf, box | front only for now; raises `ToolError` where there is no detector (real robot, until ours exists) |
| `detect_obs_vlm(camera="front")` | same format as `detect_obs`, from a vision model (OpenRouter, `cap/vision.py`); front sightings also feed the VLA check | only when the agent calls it; `cap.vision.max_calls_per_run` (shared with `ask_vision`); `ToolError` offline / no frame |
| `ask_vision(question, camera="front")` | short text answer about the front or wrist image | same limit; paid per call |
| `inference_vla(sentence)` | one VLA pick or place, arm to home before and folded after | sentence must be one of the 6 of `configs/categories.yaml`; pick needs an empty gripper, place needs the held category's container; the last sighting of the target (from `detect_obs`, carried to the current pose by odometry, at most `cap.guard.max_track_m` driven / `max_track_deg` turned since) must be within `cap.guard` of bearing 0 and of the category's stopping distance (`configs/slots.yaml`). Otherwise refused, nothing moves. |
| `read_memory()`, `write_memory(key, value)`, `add_note(text)` | memory | JSON values, size caps |

Every robot action is a queued skill (`drive`, `turn`, `arm_pose`, `pick`, `place`, source
`cap_controller`): logged, shown on the dashboard, stopped by Stop, gated by the real backend.

### Blind zone (2026-12-07)

The front camera (640x480, f 467 px, lens 0.13 m ahead of the centre and 0.068 m up, tilted
9.4 deg UP; values from `../paraflex_sim/configs/scene.yaml`, fitted to the real base.mp4) sees the
floor only from about 0.35 m ahead of the robot centre. At the stopping distance (0.25-0.28 m for
items, 0.35 m for containers) the target is out of the image. So:

- the `detect_obs` doc tells the model: centre the target from 0.4-0.6 m, then drive the rest blind;
- `inference_vla` checks the remembered sighting, tracked by odometry (team choice);
- a detection whose box is cut off at the image bottom (distance overestimated) is returned with a
  `warning` but does not replace the remembered sighting;
- `rotate()` turns to 1 deg (`circle.seat_yaw_tol_deg`), not the 3 deg scan tolerance, so small
  centring turns happen at all.

**TODO (team, 2026-12-07):** also confirm the target on the wrist camera (arm to home, detect on the
wrist image) before the VLA runs.

## One turn

1. Messages: system (robot, task, coding rules, API doc, reply format) + the last
   `cap.history_turns` turns (text only) + the new user message (observation; front + wrist images
   when the backend has them and `cap.send_images`).
2. Reply: `CONTINUE` + one ```python block, or `FINISH` (keywords at the start of a line).
   Anything else: the model is told what was wrong; nothing runs.
3. The program runs (at most `cap.turn_timeout_s`, `cap.max_calls_per_turn` tool calls).
4. Next user message: printed output, errors (traceback of the program's own lines), tool-call
   summary, observation (time left, pose, holding, placed per category, detections now, memory).

The run ends when every item is placed (`all_sorted`), at the time limit, at `cap.max_turns`, on
`FINISH` (`model_finish`), on a model/API error (`llm_error`, mission failed), or on Stop.
Each run writes `logs/cap/<run_id>.jsonl` (system prompt, every reply, code, output, tool calls).

## Running

```bash
# offline, scripted replies (free): dummy (2-4 s per mock step) or the paraflex sim
python scripts/run_mission.py --env paraflex --mission cap_sort --llm fake --replies configs/cap/fake_replies_example.yaml
# a real model through OpenRouter (PAID per call): key in the environment, never in a committed file
export OPENROUTER_API_KEY=...            # or cap.llm.api_key_file in configs/local.yaml
python scripts/run_mission.py --env paraflex --mission cap_sort --llm openrouter --model <model-id>
# dashboard: Controller cap -> mission cap_sort -> Start (uses cap.llm from the config)
python scripts/checks/check_config.py    # free: model, key, camera, prompt, detector health
python scripts/checks/show_prompt.py     # free: the full prompt -> outputs/cap_prompt.md
python scripts/checks/cap_log_to_py.py   # free: run logs -> outputs/cap_code/<run_id>/turn_NN.py
```

### Replays (dashboard: Replays, `/replay.html`)

Every CaP run writes `logs/cap/<run_id>.jsonl`. That is:
- a start line with the system prompt;
- one line per turn: reply, code, output, and tool calls with start and end times;
- an end line with the result.

It also records the front, wrist and overview (sim) cameras at 4 fps into `logs/cap/<run_id>/`
(`cap.record`; `fps: 0` turns it off). A 6-minute run takes about 50 MB.

The replay page lists every run. Pick one, then play or scrub its timeline. It shows:
- the cameras, with the boxes of the last `detect_obs` drawn on the front image (faded once the robot moves);
- the current turn's reasoning, code and tool calls (the running one highlighted), and the printed output;
- a turn bar: grey = model thinking, blue = program running, green / red / amber marks = VLA ok / failed / refused.

Older logs replay without video. `#run=<id>&t=<seconds>` links to a moment.
Keys: Space play, arrow keys ±2 s, `[` `]` turn, `,` `.` tool call.

### Approach tools (2026-12-07)

`approach_and_pick(category)` and `approach_and_place()` (cap/tools.py) do a whole pick or place:
- **Search:** turn in 40° steps, up to a full turn.
- **Centre:** from outside the blind zone. A box cut off at the image bottom makes it back up 0.15 m.
- **Last leg:** at most 0.45 m, driven blind.
- **VLA:** then the VLA call.

They only call the public tools, so the VLA check, the keep-in boundary and the logs all still apply.
The model chooses the order, where to face first, and how to recover.

Sim results (paraflex, sim only, YOLO real-image v2 service):

| Run | Sorted | Time |
|---|---|---|
| Scripted program | 6/6 | 379 s |
| Gemini 2.5 Flash-Lite | 4/6 | 289 s (US$0.006) |

Before these tools, Flash-Lite sorted 0/6. In the 4/6 run it then stopped early, because it only
called the tools when `detect_obs()` already saw the item. The prompt now says not to do that.

### Detector service (2026-12-07)

`detect_obs()` takes its boxes from `cap.detector.source`: `oracle` (sim / dummy ground truth, the
default) or `service`. The service is `scripts/detector_service.py`, which runs a YOLO model on the
GPU host (lab server now, Jetson Thor later). It listens on localhost only; reach it through an SSH
tunnel and set `cap.detector.url` in `configs/local.yaml`. The boxes go through the same camera
geometry as the oracle's. Overlapping boxes with different labels are reduced to the most confident one.

- **Freshness:** every robot step (drive, turn, arm, VLA) marks a motion. The next detection waits
  for a frame taken at least `cap.detector.settle_s` after the motion ended. With no motion since
  the last detection, that detection is returned again without a new call.
- **Size check:** off. Items are long and lie in any orientation, and the container sizes in
  `cap.oracle` are stand-ins. A sim run with the YOLO service flagged every sighting because of them.
- **Sim only:** a real detector's sighting has no object name. The mock VLA needs one, so it gets the
  nearest ground-truth object of that category.
- **Result (sim):** the scripted agent sorted 2/2 items in paraflex with the YOLO11s fine-tuned on sim
  renders (15 ms per detection; 143 s; one screw grasp missed, then retried). This is sim only.

## Open

- **Detector for the real robot** (team choice 2026-12-07): a fast local open-vocabulary detector for
  `detect_obs` (YOLO-World-L / OWLv2 / Grounding DINO, compared on `outputs/frames/` against ground
  truth on the lab server), Gemini through OpenRouter only when the model asks (`detect_obs_vlm`,
  `ask_vision`); a local VLM on the Jetson Thor later. Camera geometry: `cap.camera` (from the team's
  fit, not yet checked on the robot: `scripts/checks/projection_real.py`, read-only, still to write).
- **Which OpenRouter model** (cost per run vs. code quality); not chosen yet.
- Guard tolerances (`cap.guard`: 6 deg, 0.05 m) are design values; check against the real
  VLA's tolerance to start pose.
- "holding" after a pick = the pick skill's gripper rule (`script.vla.gripper_empty_max`); a
  wrist-image check could be added.
- The sim oracle's object sizes (`cap.oracle`) are stand-ins; they decide from how far a screw is
  "seen" in sim, not on the real robot.
