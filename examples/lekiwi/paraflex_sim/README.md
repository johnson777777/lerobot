# LeKiwi + ParaFlex in MuJoCo (port of the Isaac Sim `new_env` scene)

A MuJoCo port of the Isaac Sim task `LeIsaac-LeKiwi-NewEnv-ParaFlex-v0`. Source of truth: the package
`~/claude/suite_pkg/lekiwi_paraflex_newenv` on the Brev instance `paraflex-isaacsim` (built 2026-12-06 19:27 CST; every
file the port reads has the MD5 of its `MANIFEST.txt`). It has the LeKiwi base, the SO-ARM100 arm of `lekiwi.usd`, the
ParaFlex gripper with Fin Ray soft fins, the front and wrist cameras, and two scenes, each with its tasks:

| Scene                                    | Configs                                                                                           | Contents                                                                                                                                                                                                          |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| real set (`scene_real.yaml`)             | `real_grab_cube`, `real_grab_screw_m3x6/_m3x10`, `real_pick_tool_phillips/_slotted`               | cube, pen cup, mini drawers, two screwdrivers, M3x6 / M3x10 screws; tasks of `jjjff/paraflex-seperate`                                                                                                            |
| final scene (`scene_final.yaml`, newest) | `final_marker_red/_blue/_blue_b`, `final_screw`, `final_tool_cutter/_cutter_b/_phillips/_slotted` | blue-grey mat, grey backdrop with its sweep, black side partitions, green and blue boxes, white tin with pens, cutter, red and blue markers, two screwdrivers, two M5x40 screws; grab tasks of `jjjff/lekiwi-all` |

No scissors in either. Actions and observations use the units of the real LeKiwi client, so models trained on the
real sets run unchanged.

## Files

| File                                        | What                                                                                                                                                                                                                                        |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `export_usd.py`                             | Reads the Isaac project (USD) once and writes `assets/generated/` (OBJ meshes + `manifest.json`). Needs `usd-core`.                                                                                                                         |
| `build_scene.py`                            | Composes `assets/<config>.xml` from the manifest, the ParaFlex MJCF and a config. `ParaFlexLeKiwiSim` runs it when the XML is missing.                                                                                                      |
| `paraflex_env.py`                           | `ParaFlexLeKiwiSim`: reset / step / observation in dataset units, servo models, judge of the Isaac task.                                                                                                                                    |
| `paraflex_config.py`                        | YAML loader (the Isaac `base:` merge rules), offset sets of `real_sim.py`, unit maps.                                                                                                                                                       |
| `eval_smolvla.py`                           | Offline check (real frames -> policy), replay check (real actions -> sim), closed loop.                                                                                                                                                     |
| `nav_box.py`                                | Navigation: drive to the front of the green or blue box by visual servoing (see below).                                                                                                                                                     |
| `nav_object.py`                             | Navigation to any of the 10 objects of the arena: containers to their place-ready pose, the others to where the real robot grasped them (see below).                                                                                        |
| `nav_pipeline.py`                           | The same with cameras only: OWLv2 + SAM2 find the container, then the target's object beside it; optionally the wrist camera centres it (see below).                                                                                        |
| `vision.py`                                 | OWLv2 + SAM2 wrapper, box filters, floor contact of a mask, wrist camera at rest, target track on odometry, injected detector faults.                                                                                                       |
| `arena.py`                                  | Layouts of the closed arena (`configs/arena_final.yaml`, MuJoCo only): objects along the walls, robot in the middle.                                                                                                                        |
| `view.py`                                   | Viewer window for any config, optional base driving.                                                                                                                                                                                        |
| `configs/`                                  | The Isaac configs (`configs/new_env/*.yaml`), unchanged, plus `arena_final.yaml` (MuJoCo only, not on Brev).                                                                                                                                |
| `assets/paraflex_src/`                      | The ParaFlex MuJoCo model and meshes (FrederikHasecke/paraflex-gripper, Apache-2.0, see its `LICENSE`, `NOTICE`), copied from the Isaac package by `export_usd.py`.                                                                         |
| `assets/generated/`, `assets/paraflex_src/` | Committed as written by `export_usd.py` (about 325 MB, meshes in Git LFS, `assets/.gitattributes`): `git lfs pull` after the clone is enough to run the sim. The LeKiwi meshes come from LeIsaac (Apache-2.0, `generated/LICENSE.leisaac`). |

## Setup

```bash
# 0. the exported assets are in the repository (Git LFS): fetch them
git lfs install && git lfs pull --include "examples/lekiwi/paraflex_sim/assets/**"
# 1. only to re-export them (Isaac scene changed): copy the Isaac package from the Brev instance
#    (read only there; another worker uses its GPU) and export it
rsync -a --delete --exclude new_env_runs --exclude outputs/real_lekiwi_all \
    paraflex-isaacsim:claude/suite_pkg/lekiwi_paraflex_newenv/ ~/paraflex_ref/lekiwi_paraflex_newenv/
uv venv ~/paraflex_ref/.venv-usd --python 3.12 && VIRTUAL_ENV=~/paraflex_ref/.venv-usd uv pip install usd-core numpy
~/paraflex_ref/.venv-usd/bin/python examples/lekiwi/paraflex_sim/export_usd.py --isaac-root ~/paraflex_ref/lekiwi_paraflex_newenv
# 2. the scene (also done on first use)
python examples/lekiwi/paraflex_sim/build_scene.py --config real_grab_cube.yaml
# 3. WSL: render on the NVIDIA GPU (without it Mesa falls back to llvmpipe once lerobot is imported: 6x slower)
export MUJOCO_GL=egl MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
python -m pytest examples/lekiwi/paraflex_sim/tests -q
```

## Use

```bash
cd examples/lekiwi/paraflex_sim
export MUJOCO_GL=egl MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
python view.py                                           # viewer window (first frame after ~15 s), Ctrl+C to quit
python view.py --config scene_final.yaml                 # the newest scene, fixed layout (as Isaac's run.py check)
python view.py --config final_marker_red.yaml --seed 3   # a task of the final scene: the target gets a sampled pose
python view.py --config real_pick_tool_phillips.yaml --seed 3 --base 0.05 0 15   # another task, base driving
python eval_smolvla.py --episodes 1 --tasks cube --view  # watch SmolVLA: viewer + front | wrist insets at the bottom
rerun --web-viewer &                                     # Rerun, as --display_data on the real robot; open http://localhost:9090
python eval_smolvla.py --episodes 1 --tasks cube --display   # (WSL: Rerun's native viewer cannot start, use the web one)
python eval_smolvla.py --episodes 5 --tasks cube --video-dir out   # an mp4 per episode: front | wrist with the status
```

```python
from paraflex_env import ParaFlexLeKiwiSim

# configs: real_grab_cube.yaml, real_grab_screw_m3x6.yaml, real_grab_screw_m3x10.yaml,
#          real_pick_tool_phillips.yaml, real_pick_tool_slotted.yaml
with ParaFlexLeKiwiSim("real_grab_cube.yaml") as sim:
    obs = sim.reset(seed=0)  # robot at robot.pose, arm at the real rest pose, target sampled
    obs = sim.step({"arm_gripper.pos": 100.0, "x.vel": 0.1, "theta.vel": 30.0})  # missing keys hold
    sim.task_status()  # judge of the Isaac task + a looser "lifted and held"
```

- `arm_*.pos`: degrees of the real arm calibration. Sim joint = dataset angle - offset set C (`export.offset_set`).
- `arm_gripper.pos`: 0 (closed) .. 100 (open) -> jaw opening -1.7 .. 25 mm (the Isaac map).
- `x.vel`, `y.vel`, `theta.vel`: robot frame, forward m/s, left m/s, counter-clockwise deg/s (LeKiwi client).
- `front`, `wrist`: RGB 480 x 640 after a JPEG round trip (the wrist image is landscape, as stored in the dataset).
- Base: planar joints `base_x`, `base_y`, `base_theta` (world frame) with velocity drives, as in `lekiwi.usd`; no wheel
  physics. `sim.base_pose`, `sim.set_base_pose()`. The room has a floor of 8 x 8 m and one back wall centred at
  y = 0.48 m (face at 0.4675); the final scene adds the side partitions at x = +-0.56 m (y -0.45 .. 0.4675, 0.6 m high).

## Navigation: drive to a box (`nav_box.py`)

```bash
python nav_box.py --mode vision --episodes 10 --boxes green_box blue_box --output out/nav.json
python nav_box.py --mode vision --episodes 1 --view                     # watch it (front image inset)
python nav_box.py --mode privileged --episodes 20                       # controller on the true box pose
```

- **Goal** ("in front of the box"): the place-ready pose of the Isaac final tasks (`random.robot_frame` of the boxes in
  `final_screw.yaml`, `final_tool_*.yaml`, from the real place episodes): box centre 0.28-0.40 m forward, +-0.15 m
  right, yaw +-10 deg, rectangle >= 0.22 m from the robot centre, half its outline in the front image; plus no robot
  contact on the way. The controller aims at 0.35 m / 0 / 0 deg (the fin tips are 8 cm from the box there).
- **Scene** (default `--config arena_final.yaml`): the user's closed arena, 1.8 x 1.8 m inside four black walls
  (0.6 m high [P]), with every object of the final scene placed along a wall by `arena.py`: containers (boxes, tin)
  against the wall, the others 5-12 cm off it [P], each long side parallel to its wall; every object keeps a clear
  approach corridor (robot circle from 0.55 m to its stop pose), so the robot, starting within +-0.25 m of the centre
  at any heading, needs no obstacle avoidance. `--config scene_final.yaml` keeps the open room of the Isaac final
  scene (boxes in their `final_objects.yaml` ranges, loose objects parked, start 0.9-1.8 m back, heading +-60 deg).
  The base floats 3 mm above the floor, so anything on the floor is an obstacle.
- **Perception** (front camera only): HSV mask of the box colour without the robot's own pixels, the box pose from the
  silhouette of its known shape, and its yaw from the bottom edge back-projected onto the floor while that edge is in
  the image (box centre beyond ~0.43 m). Calibrated camera: the Isaac front camera.
- **Control**: search (turn), approach to a stand-off 0.55 m from the box along its normal (facing the box while far,
  squaring up near it), then straight in on wheel odometry (the box's bottom edge leaves the image). The sim base does
  not slip, which flatters the last 20 cm.
- **Travel pose**: at the arm's rest pose the fins fill 69 % of the sim front image (53 % of its lower half; the sim
  gripper sits ~5 cm nearer to the lens than the real one), so the episode folds the arm into `TRAVEL_POSE` (elbow
  and wrist folded up, 1 % of the image) for the drive and unfolds it back to rest at the stop (1.5 s each way). The
  real robot can drive either way; its rest pose hides only the top-right corner.

## Navigation: drive to any object (`nav_object.py`)

```bash
python nav_object.py --mode oracle --episodes 10 --output out/nav_objects.json          # all 10 objects
python nav_object.py --mode oracle --targets cutter m5x40_screw_a --episodes 1 --video-dir out/videos --video-overview
python nav_object.py --mode privileged --episodes 10 --odo-error 0.03                   # controller only, 3 % odometry error
```

- **Stops** (`arena.TARGETS`, the one source for the layout sampler, the controller and the judge): a reference point
  straight ahead of the robot centre, the robot facing the wall the object stands at.
  - Containers (green box, blue box, white tin `mesh_pen_cup`): the box centre at 0.35 m; success = the Isaac
    place-ready region as in `nav_box.py` (yaw +-10 deg, the tin +-30 deg).
  - Objects to be grasped: the grasp point (the `grasp_offset` of the configs) at the median distance of the real
    grasps; success = the grasp point inside the p10..p90 of the gripper point at the close of the real grab episodes
    of `jjjff/lekiwi-all` (rev a18a839, forward kinematics of the command, offset set C):

    | category                                                    | real grasps | aim (forward) | region forward / right (cm) |
    | ----------------------------------------------------------- | ----------- | ------------- | --------------------------- |
    | screw (either M5 counts: a detector cannot tell them apart) | 21          | 24.6 cm       | 21.1..31.7 / -6.2..5.8      |
    | marker (red, blue)                                          | 24          | 26.2 cm       | 21.7..32.4 / -3.7..7.4      |
    | tool (phillips, slotted, cutter)                            | 19          | 27.7 cm       | 23.3..34.3 / -10.6..4.3     |

    The heading at the stop is reported, not judged: the real data says nothing about it. The stand-off (last camera
    fix) is 0.45 m for these (0.55 m for containers): the floor is in the front image only beyond 0.345 m.

- **Oracle perception** (`--mode oracle`): MuJoCo's segmentation of the front image stands in for a trained detector:
  one mask per class, no part ids, nothing below the configs' `seen_at_reset` pixel floors (20 px screws, 200 px the
  rest). Position: containers by the silhouette fit of `nav_box.py` with the class footprint; the others by the mean
  of their mask back-projected to half the class height (the middle of the object, not its grasp point). Heading:
  the foot of the black wall behind the target (`wall_lines`: per column the lowest dark-to-floor edge on pixels that
  are neither robot nor object, back-projected onto the floor, RANSAC), else a container's own edge yaw;
  `YawGate` holds the heading through jumps of more than 30 deg (box-edge flips, the other wall at a corner) unless
  they last 5 frames. A container edge more than 30 deg off the wall line is dropped as a flip.
- **Wall line alone** (robot set on a grid in front of each wall, 0.40-0.90 m, +-30 deg, 3 layouts): median error
  0.05 deg and 2 mm. Where an object hides the wall foot, the edge of its top against the black wall looks like a
  wall line farther away; the object pixels of the detector masks remove those columns.

## Navigation, cameras only: container, object beside it, position check (`nav_pipeline.py`)

```bash
python nav_pipeline.py --targets m5x40_screw_a marker_red phillips_screwdriver --episodes 20 --seed 61 \
    --output out/pipeline.json --video-dir out/pipeline_videos
python nav_pipeline.py --drop 0.3 --false-box 0.3 ...          # injected detector faults
python nav_pipeline.py --latency 24 --odo-error 0.05 ...        # 0.8 s from image to estimate, 5 % odometry error
python nav_pipeline.py --front-pitch-err 1 ...                  # the estimator's front camera model 1 deg off
python nav_pipeline.py --wrist ...                              # stage 3 on (off by default, see below)
python nav_pipeline.py --look-pose ...                          # stage 2 on the wrist camera (experimental, see below)
python nav_pipeline.py --video-overview ...                     # with --video-dir: front, wrist and overview, real time
python nav_pipeline.py --resume --output out/pipeline.json ...  # keep the episodes in the file, run the rest
```

Needs a CUDA GPU (about 2.8 GB) and `transformers` with `Sam2Model` (tested with 5.22, torch 2.14); both models come
from the Hub on first use. About 30 s per episode on the RTX 4060 laptop. Run one such process at a time. Under WSL
a call that waits for the GPU sometimes never returns (7 times in about 600 episodes, mostly inside OWLv2's text
encoder, always with MuJoCo's EGL rendering in the same process); every episode runs under a watchdog
(`--watchdog-s`, 300 s) that writes the stacks to the log and exits, and the results file is written after every
episode, so `--resume` goes on from there.

No MuJoCo segmentation and no true poses: what the real robot would have. The layout is the paired layout of
`arena.py` (the user's rule of 2026-12-07: each small object beside the container it goes to, so the robot finds the
container first and looks for the small object only next to it). `pairing.own_wall` gives each container a wall of
its own and keeps the other groups' objects out of a container's search zone; `pairing.offset` is at most 0.55 m. With
these rules everything small in a search zone belongs to the target's category, as the real tasks are worded ("Grab
the screw", "Pick up the tool", "Grasp the marker").

| stage         | what                                                                                                                                                                                                       | perception                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1             | drive to the container's stand-off (0.55 m, facing the wall)                                                                                                                                               | OWLv2 (`google/owlv2-base-patch16-ensemble`) prompts per container; a box counts only if its container class scores above the other containers ("green box" scores up to 0.5 on the blue box). SAM2 (`facebook/sam2.1-hiera-base-plus`) mask of the box, then the silhouette fit of `nav_box.py`; heading from the wall-foot line                                                              |
| 2             | drive along the wall (±0.35 m, 0.08 m/s, 1.5 s held at each end), then approach the object and go straight in on odometry, as `nav_object.py`, the object's middle aimed at the middle of the grasp region | OWLv2 objectness (class-agnostic) >= 0.05 or a small-object prompt >= 0.05; not the container, not cut by the image edge; bottom edge on the floor near the search zone, then the best 6 by score; SAM2 mask; inside the search zone; length along the wall within the class's. Locked after 2 of the last 4 detector calls; seen only once: the robot goes back to that place and looks again |
| 3 (`--wrist`) | arm to rest, then move the base until the object's middle is at the middle of the grasp region                                                                                                             | the wrist camera at the rest pose as a fixed camera over the floor (`vision.WristCamera`), same detector, the robot's own pixels masked; an object only within 6 cm of where it is expected; not seen: 5 cm forward, then back; never seen: back to where stage 2 stopped                                                                                                                      |

- **Position of a small object** (`vision.floor_contact`): the lowest mask pixel of each image column, back-projected
  onto the floor, near edge + half the class depth. The front camera (6.8 cm above the floor) sees the floor at 9 deg
  at 0.45 m and 4 deg at 0.9 m: 1 cm of assumed object height moves a point at 0.45 m by 6.6 cm (the mean at half the
  target's height put the cutter and the slotted screwdriver 6 cm short).
- **Where to stop**: the grasp point lies 2 cm (marker) to 4.5-5 cm (tools) from the middle, along the object, and a
  detector cannot tell the ends apart. Stages 2 and 3 put the middle at the middle of the region, which leaves both
  ends inside it (the tool region spans 14.9 cm across). With the middle straight ahead, the grasp point of a
  screwdriver fell 4.4 cm right, out, in 4 of 10 stage-2-only episodes.
- **Heading**: the wall-foot line counts only if it lies behind the target's own floor contact. Both are floor points,
  so a camera pitch error moves them alike; checked against the silhouette fit of the round tin, a 1 deg error put
  the wall in front of the tin and the robot steered by the tin's own (meaningless) edge yaw.
- **Timing**: the detector runs every 10 control steps (3 Hz; OWLv2 + SAM2 270-290 ms per call on the RTX 4060
  laptop) and its estimate is applied 12 steps (0.4 s) after the image was taken. `vision.Track` keeps the target in
  the odometry frame between detector calls and through that delay, and drops it after 1 s without a detection.
- **Faults** (`--drop`, `--false-box`): a share of detector calls returns nothing / gets a random small box with a
  high objectness on the floor band.
- Success: as `nav_object.py` with any object of the category (the grasp point inside the region of the real grasps,
  no contact), judged after the last stage.

**Results** (episodes per category; code A: before the region-middle aim, the wall-behind-the-floor-contact rule and
the return after a vain wrist search; B: with them, wrist radius 8 cm; C: the final code). Seeds 32, 41 and 61 were
not used while developing; seed 31 was: the fixes of B and C came from its failures and were checked on the same 30
layouts. 60/60 on seed 61 means a success rate of at least 95 % at 95 % confidence, 20/20 per category at least
86 %. The last change, stage 2's floor filter before the best 6 boxes (`vision.near_small_boxes`, item 3 below), came
after the C rows: seed 61 again gave 60/60 with every stop the same to 0.1 mm (more than 6 boxes in 17 of 1007
detector calls, a different set for SAM2 in 1).

| condition (seed)                                              | code | stage 3 | screw | marker | tool  | failures                                                                                      |
| ------------------------------------------------------------- | ---- | ------- | ----- | ------ | ----- | --------------------------------------------------------------------------------------------- |
| nominal (61)                                                  | C    | off     | 20/20 | 20/20  | 20/20 | none; median 18 s per episode                                                                 |
| nominal (31, tool 32)                                         | A    | on      | 20/20 | 20/20  | 21/21 | none (6 tools put into the region by stage 3)                                                 |
| nominal, stage 2 alone (31)                                   | C    | off     | 10/10 | 10/10  | 10/10 | none                                                                                          |
| the same layouts                                              | A    | off     | 10/10 | 10/10  | 6/10  | grasp point 4.4 cm right of the region x4 (the middle aimed straight ahead)                   |
| detector: 30 % of the calls empty, 30 % with a false box (41) | C    | off     | 10/10 | 10/10  | 10/10 | none (code A with stage 3: 30/30 too)                                                         |
| latency 0.8 s + odometry scale error 5 % (41)                 | C    | off     | 10/10 | 10/10  | 10/10 | none (code A with stage 3: 30/30 too)                                                         |
| front camera model pitched +0.5 / -0.5 deg (31)               | C    | on      | 20/20 | 20/20  | 20/20 | none (also 60/60 before stage 3)                                                              |
| pitched -1 deg (31)                                           | B    | on      | 10/10 | 10/10  | 9/10  | tool 0.5 mm outside the region                                                                |
| pitched +1 deg (31)                                           | C    | on      | 10/10 | 9/10   | 9/10  | contact: the marker beside the tin x1, a side wall x1                                         |
| pitched +1 deg, stage 2 alone (31)                            | B    | off     | 10/10 | 9/10   | 9/10  | the same two                                                                                  |
| pitched +1 deg (31)                                           | A    | on      | 10/10 | 4/10   | 5/10  | wall line dropped at the round tin x6, wrist probes left the robot 5 cm back x4, side wall x1 |
| wrist lens model 85 deg, the camera 70 (31)                   | C    | on      | 10/10 | 10/10  | 8/10  | stage 3 moved 2 good stops out of the region                                                  |

Failures of the final code come from calibration errors only. At +1 deg the robot drove into the marker beside the
tin (one layout; the same layout passes in `nav_object.py`, whose detector is the segmentation, every frame, with no
latency: which difference matters was not isolated), and the stage-1 approach to the blue box curved into a side
wall (one layout). At -1 deg (code B) the front estimate of the phillips' middle was 4 cm off along the wall (not
looked into) and its grasp point stopped 0.5 mm outside the region; stage 3 did not see the screwdriver either: in
the wrist image at rest it ran past the image edge and OWLv2 boxed only its shaft. In the nominal run the largest
such error, 5.2 cm, came from two tools lying side by side (the slotted screwdriver and the cutter) in one SAM2
mask; the grasp point of one of them still landed inside. Stage 3 had little to do once stage 2 aimed at the middle
of the region: over 5 runs of the same 30 layouts (150 episodes) stage 2 left two stops outside the region (one
after a stage-1 collision), and stage 3 saw neither object; with the right lens model it moved no good stop out (120
episodes), with a lens model 15 deg off it moved 2 of 30 out. It is off by default until the wrist camera is
calibrated; the sim's grasp region is wide, so the real gripper may still want it.

**On the real robot.** The sim proves the logic, the timing and the geometry, not the detector on real images or the
real cameras. Before the first real run:

1. **Placement**: keep the rules above on the real floor: each container at a wall of its own, the target's
   objects beside it (0.20-0.55 m along the wall, on either side), nothing of another group in that stretch. The
   detector does not need to know what a screw is then; on real wrist frames it does not reliably (below).
2. **Front camera**: `FrontCamera` must be the real front camera's pose and lens (the Isaac front camera here). 1 deg
   of pitch moves a floor point at 0.45 m (the last fix) by 6 cm and at 0.6 m by 11 cm. Fit the pitch to tape marks
   on the floor at 0.45-0.9 m to within 0.5 deg (table: 60/60 at ±0.5 deg, 3 failures in 60 at ±1 deg).
3. **Detector on real front images**: partly checked. On real front frames of `jjjff/lekiwi-all` (grab episodes:
   the arm in view, objects nearer than the search zone, no container excluded) OWLv2 at the 0.05 threshold gives
   some 20 small-object boxes a frame (the gripper's screw heads, the mesh pen cup, marks on the wall), and the best
   6 by score alone left out 9 of 39 labelled objects lying in view. Stage 2 therefore drops boxes whose bottom edge
   is not on the floor near the search zone before it keeps the best 6 (`vision.near_small_boxes`); whether that
   would have kept those 9 was not measured, and it cannot drop boxes that end on the floor inside the zone (robot
   parts in view). Those labels are OWLv2's own (DINOv2 for the class), so the check says nothing about OWLv2's
   recall. Still to do before the first closed-loop run: record one drive along a wall with the arm at its travel
   pose and the objects at 0.45-0.9 m, run stage 2's detector on it and count the boxes left after the filter (more
   than 6: mask the robot's own pixels before the cap, or raise it).
4. **Latency**: the detector runs on the laptop (2.8 GB of GPU memory), the images come over WiFi. Measure image
   age at the detector and pass it as `--latency` (steps of 1/30 s) in a sim run first; 0.8 s passed (table).
5. **Odometry**: the sim base does not slip; the blind leg is 0.20 m. The table's 5 % scale error covers a uniform
   error, not wheel slip on a turn.
6. **A detector call can block** (above): the real control loop must not wait on it. Run the detector in its own
   thread or process, keep driving on `vision.Track`, and stop the base when no estimate is younger than `--lost-s`.
7. **Stage 3, later**: it needs the wrist camera's lens (checkerboard) and its pose at the commanded rest pose (a
   few floor marks at known places; the sim uses the 70 deg FOV placeholder of `paraflex.yaml`), a rest pose that
   repeats (the real episodes end with pan spread about +-10 deg: command the rest pose), and the robot's own pixels
   at that pose drawn once (`sim._wrist_self` in the sim). Then `WristCamera` takes the fitted pose instead of the
   sim's.

**Stage 2 on the wrist camera (`--look-pose`, experimental).** The front camera sees the floor at 4-9 deg from 6.8
cm up, hence its sensitivity to pitch (6 cm per deg at 0.45 m). With `--look-pose` the arm drives in `LOOK_POSE`:
the rest pose with the wrist flexed to 30 deg, rolled to -11.2 deg and the gripper open. The wrist camera then looks
ahead and down at 45 deg from 25 cm (0.8 cm per deg of pitch at 0.45 m); the fin tips reach into the top 3 % of the
front image. Stage 1 stays on the front camera; stage 2 runs on the wrist image turned upright
(`vision.rotate_camera`, `upright_turns`), the jaws masked, the camera calibrated once at the pose. Found on the
way: with the gripper closed, or the wrist at 20 deg, the fins hide the floor straight ahead nearer than 0.55 m,
beyond the stand-off of the last fix (0.45 m); and OWLv2 boxed the arm's own shadow between the open jaws
(candidates nearer than the stand-off minus 0.10 m are dropped). In the sim: 21/21 (one or two episodes of each
category on seed 61, then 15 screw episodes of the seed-61 set, where the stop estimate was as good as the front
camera's: 0.1 vs 0.2 cm median). Not measured: `--look-joint-err` (each return to the pose missing it by a few
degrees per joint, the error this mode adds) and a pitched front camera. On the real robot first: the front image in
this pose, wrist frames of a drive along a wall (the detector offline), and the pose's repeatability (about 10
returns, a floor mark in the wrist image).

Real wrist frames (a one-off check, not in the repo: the first frame of each of the 121 `jjjff/lekiwi-all` episodes,
arm at rest, the auto-labels of `lekiwi-all` as truth, the robot's own pixels removed with a hand-drawn polygon; the
auto-labels are OWLv2 boxes with DINOv2 classes, checked by eye, so this measures what stage 3's filters keep, not
what OWLv2 misses): of the 89 frames with a labelled object of the task's category, stage 3's candidates contain one
in 68 at the 0.05 threshold (62 at 0.1; 81 at 0.1 without the polygon, where the robot's own screw heads count too),
with 1.7 candidates per frame (1.5 at 0.1). The first candidate is of the task's category in 53 (47 at 0.1): those
scenes mix categories. Finding small objects works on real images; telling the categories apart does not, hence the
placement rule. **No trained detector is needed so far**; this stays open until the front recording of item 3. One
becomes worth training (YOLO on auto-labelled `lekiwi-all` frames; Ultralytics is AGPL, keep it in an env of its
own) if the real layout cannot keep the categories apart, or if OWLv2 misses objects on real front images at
0.45-0.9 m.

## What is ported and what is MuJoCo's own

Ported from Isaac: the meshes and joint frames of `lekiwi.usd` (so offset set C, `arm_start` and the joint limits of
the configs keep their meaning), the ParaFlex mount on the wrist roll link (from the jaw joint frames of
`lekiwi_paraflex_soft.usd`), the camera poses and fields of view, the root height (0.03594 m), object meshes /
collision shapes / masses / colours, the colours of the spawned robot (white arm and gripper, black base), the planar
base, the servo rate limit and cap of the gripper (`robot.servo`), the judge (`pick.py` `held()`).

MuJoCo's own: the jaw actuator and Fin Ray fins of the ParaFlex MJCF (`solmix="100"` -> `priority="1"`: MuJoCo 4 has no
solmix), the STS3215 arm actuators of that MJCF with gravity compensation (Isaac turns the arm's gravity off), 600 Hz
physics, a 5-frame dead time on the arm command and no extra gripper dead time (both fitted by replaying real
episodes, below), headlight + one directional light in place of the dome and softbox (levels fitted to the Isaac
renders of the final scene).

## Checks (2026-12-06)

| Check                                                                                                           | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ParaFlex MJCF under MuJoCo 4.1 (`check_models.py` of the source)                                                | squeeze 6.4-6.6 N on the 30 mm box, lifts 1 kg, drops 1.5 kg: the README values                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Mount (`export_usd.py`)                                                                                         | right jaw within 0.23 mm, wrist camera within 0.28 mm / 0.16 deg of the Isaac robot json                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Reset state                                                                                                     | `[-4.70, -103.78, 96.44, 77.62, 8.83]` deg, gripper 2.02 %: the real rest pose of `paraflex.yaml`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| FK of the real close commands (32 cube episodes)                                                                | gripper point 3.53 cm above the floor (p10-p90 2.67-4.60); Isaac: 3.33 (2.49-4.40)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Replay of real actions, 12 episodes                                                                             | arm error 0.5 / 1.5 / 2.3 / 1.2 / 0.4 deg (pan .. roll) with the 5-frame delay; 1.1 / 6.2 / 4.9 / 2.9 / 1.1 without                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Replay of real cube grasps, cube placed under the close point                                                   | 4/6 lifted; hold reading 5.0 % (real 7.3 %)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Base (`CONTROL.md`)                                                                                             | 0.05 m/s for 1 s -> 49.6 mm (Isaac 49.4), 17.19 deg/s for 1 s -> 17.19 deg, heading and read-back correct                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| SmolVLA on real frames (6 episodes, 58 chunks of 50)                                                            | action error 0.5-2.8 deg, gripper 1.6 % (hold-the-state baseline 4-36 deg)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| SmolVLA closed loop (`jjjff/smolvla_paraflex_unfrozen`, 15 s per episode; before the wall / lighting fix)       | wrist 70 deg: cube 1/5 lifted and held, screw 0/5, tool 0/1 (run stopped on a layout error, fixed); wrist 85 deg: 0/15. Isaac judge 0 everywhere. The first close is commanded 12-15 cm above the floor in most episodes (real cube closes: 2.7-4.6 cm)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Speed (RTX 4060 laptop, WSL)                                                                                    | per step: physics 7 ms, front + wrist rendering 256 ms (GPU ~23 % busy: OpenGL -> D3D12 translation on the CPU and synchronous readback), SmolVLA 864 ms per 50-action chunk (13.4 k kernel launches, 167 ms of GPU kernels)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Final scene against the Isaac renders of the same fixed layout (`new_env_runs/m3/final_scene`)                  | same layout in overview, front and wrist; objects move < 0.4 mm in 1 s; brightness of floor / backdrop patches log-ratio rms 0.11 (backdrop ~13 % darker)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| The 8 `final_*` task configs                                                                                    | build, reset and settle (other objects < 0.4 mm)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `nav_box.py`, privileged (true box pose), 20 + 20 episodes                                                      | 40/40, no contact, median 8 s, error 0.1 cm / 0.2 cm / 0.3 deg                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `nav_box.py`, vision, 33 episodes (run stopped early)                                                           | 29/33 success (green 14/16, blue 15/17), 31/33 ended in the goal region; successes median 8.2 s, error 0.9 cm / 0.2 cm / 0.3 deg (max 1.3 cm, 2.0 deg). Failures: 4 touched a side partition (2 of them still parked in the goal, 2 stuck until the 40 s timeout, one after a 90 deg yaw flip of the estimate)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `nav_box.py` in the arena (`arena_final.yaml`, 10 cm near clip, travel pose), privileged 10 + 10 / vision 5 + 5 | privileged 20/20 without the travel pose and 10/10 with it, no contact; vision 9/10 (green 4/5, blue 5/5), all 10 ended in the goal region, no wrong box; successes median 11 s including 3.4 s of arm folding, error median 0.7 cm / 0.2 cm / 0.3 deg (max 1.0 cm, 0.4 deg). The failure touched a side wall on the way (yaw estimate off by 23 deg on average in that episode)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `nav_object.py`, privileged, 10 objects x 10 (and again with 3 % odometry scale error)                          | 100/100 and 100/100, no contact; stops within 0.4 cm and 0.5 deg of the aim                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `nav_object.py`, oracle (segmentation as detector)                                                              | Development runs, 10 objects x 10, code changed between batches: 99/100, no contact. Fixes found there: the wire-mesh tin's lattice mask filled to its hull; dark markers and the cutter lying at the wall gave false wall lines (object pixels now excluded on both sides of the edge, the line must lie behind the target); the image renderers' 4x multisampling blended segmentation ids at edges into scattered pixels of out-of-view objects (one phillips episode drove to the wrong place; `segment()` now renders without multisampling, which also fixes `visible_px`). Final code, 10 objects x 3: 30/30, no contact, median 9-19 s per episode, final yaw within 0.8 deg. Containers stop at 0.34-0.35 m (the tin 0.32-0.34: the box-shaped fit of a round tin reads it 2 cm far); graspables: the grasp point inside the real-grasp region every time, the object middle aimed at instead of the grasp point puts it up to 2 cm (screwdrivers) / 4 cm (cutter) sideways; 4 of 6 screw episodes went to the other M5 screw (counted) |
| `nav_object.py`, oracle, again after the wall-behind-the-floor-contact rule (2026-12-07), 10 objects x 3        | 29/29, no contact (the last episode cut by the run's time limit)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |

**Camera near clip (fixed 2026-12-06 late):** until then the cameras clipped at MuJoCo's relative default
(`znear x model extent`: 45 mm in the real-set scenes, 41 mm in the final scene, 19 mm in the arena) instead of
Isaac's 10 mm (`clipping_range=(0.01, 50.0)`), which cut the fins and jaws near both lenses out of the images. Results
above that use images were taken with that clipping: the SmolVLA closed loop and the wrist-FOV fit (both cameras),
the open-room `nav_box.py` runs (front camera; the clipped fins hid less of the box). Rerun them before relying on
their numbers.

## Known gaps

- Final scene: the place half of the tasks (`final_tasks.py`: release into the tin / box, its judge) and the
  sampler rules of `final_common.yaml` (optional objects `random.present`, pens put back into the tin, the robot box,
  the container in front of the robot) are not ported; the target gets a pose in its reach region, the other objects
  stay at their config poses. The arm casts a hard shadow (one directional light) where Isaac's softbox gives a soft one.

- Front camera: with the same joint state the gripper looks about 1.5 x larger (closer) than in the real front image.
  The Isaac renders show the same; the kinematics agree with Isaac within 2 mm, so this comes from the Isaac robot
  (SO-ARM100 links of `lekiwi.usd`, the CAD camera pose), not from the port.
- Wrist camera: 70 deg vertical FOV is the placeholder of `paraflex.yaml` ("the real lens is not fitted yet"). A fit
  of the FOV alone to the real fin silhouette peaks at 85 deg with IoU 0.33 (0.27 at 70 deg): the real fins span about
  twice the height, so the pose or the lens distortion differs too. `wrist_fovy_deg=85` is available, 70 is the default.
- The gripper holds the cube at 5.0 % where the real one reads 7.3-8.6 %: the MJCF jaw squeezes harder than the real
  servo (Isaac fitted its PhysX force limit to 8.6 %; not tuned here). It also opens slower: 50 % is crossed 14 frames
  after the command, 10 on the real robot; the servo rate limit (100 %/s) does not change that, the jaw's own reflected
  rotor inertia and damping do.
- The Isaac judge needs the arm back within 0.1 rad of `robot.arm_start`; real episodes end at their own rest pose
  (pan spread about +-10 deg), so `task_status()` also reports `lift_success` (lifted and held, anywhere).
- The target sampler uses the reach region of the configs and the rendered visibility rule (`seen_at_reset`), but not
  the grasp-plan check and the min-gap rules of the Isaac sampler; the other objects stay at their fixed poses.
- No textures: flat floor colour, plain walls; MuJoCo's rasteriser has no reflections (the steel looks flat grey).
- Rendering: about 100 ms per camera on an RTX 4060 laptop GPU through WSL's D3D12 layer (57 ms without shadows).
