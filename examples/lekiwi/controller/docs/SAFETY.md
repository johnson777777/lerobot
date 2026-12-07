# Safety

The software Stop is **not** a certified emergency stop. Keep a physical way to cut power within reach whenever the real robot is connected.

- **One command owner.** The executor is the only path to motor commands; a skill's port checks ownership on every command. Manual and autonomous commands never run at the same time.
- **Default safe.** The app starts on the dummy backend. The real backend is **read-only** until `real.motion.enabled: true` (configs/local.yaml) **and** an explicit Arm in the current session (dashboard button, or `scripts/run_mission.py --arm` with a typed confirmation). Automated tests never touch hardware (fake LeKiwi client).
- **Gates on the real robot** (`docs/REAL_BACKEND.md`):
  1. base keys, clamped to creep limits (`real.motion.max_*`, placeholders);
  2. a fresh observation for every command, else disarm;
  3. gripper only with `gripper_enabled` + `gripper_range` (clamped): the dry run;
  4. every arm joint only with `arm_enabled`, each target at most `arm_max_step_deg` from the observed position: arm poses and VLA runs.
  Stop, disconnect and environment change disarm.
- **Keep-in circle.** The base never leaves an odometry circle around its start pose (`circle.keep_in_radius_m`). Odometry drifts: keep the layout well inside it and re-centre the robot between runs.
- **Communication loss.** The Pi's `lekiwi_host` stops the base after 500 ms without commands. It does not reset arm targets. Stock `lekiwi_host` exits after `connection_time_s` (default 30 s; start it with `--host.connection_time_s=3600`) and then **disables arm torque** (the arm drops).
- **Stop semantics.** Stop revokes command ownership, cancels the running skill, sends one zero-velocity command (arm held), disarms, and requires an explicit restart. It does not disable arm torque (would drop a held object).
- **Mock results are not evidence.** Mock skills (dummy) and the mock VLA (paraflex) never establish physical success.
- **Code-as-policy** (`docs/CAP.md`). Programs written by a language model reach the robot only through the tools, and every tool action is a queued skill with the same gates (per-call distance / angle caps, keep-in, the VLA guard, Arm, Stop). The sandbox prevents accidents (no files, no network, time and call limits); it is not a security boundary. On the real robot a person stays at Stop for the whole run; no unattended model runs. The sim oracle detector is ground truth: a sim pass says nothing about the real detector or model.
- **Network.** The API binds to localhost; use an SSH tunnel. Never expose robot control publicly. Addresses live in `configs/local.yaml` (gitignored).
- **Fingers.** Keep fingers out of the gripper during dry runs and VLA runs.
