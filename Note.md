RPi:
<!-- python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600   --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 480, "height": 640, "fps": 30, "fourcc": "MJPG", "rotation": 90}}' -->
python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600   --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}'

PC:
python examples/lekiwi/record_real.py --tasks "Pick up the tool" "Grab the cube" "Put the tool in the basket" "Grab the screw" --ip 192.168.0.17 --repo-id jjjff/test-paralflex0 --leader-port=/dev/ttyACM0 --num-episodes 50

python examples/lekiwi/record_real.py --tasks "Grab the screw" "Pick up the tool" "Grasp the marker" "Place the screw in the green box" "Place the tool in the blue box" "Place the marker in the white bin" --ip 192.168.0.17 --repo-id jjjff/lekiwi-all --leader-port=/dev/ttyACM0 --num-episodes 100 --leader-port=/dev/ttyACM0 


resume:
<!-- python examples/lekiwi/record_real.py   --tasks "Pick up the tool" "Grab the cube" "Grab the screw"   --ip 192.168.0.17 --repo-id jjjff/paraflex-seperate --leader-port=/dev/ttyACM0   --num-episodes 20 --resume   --root ~/.cache/huggingface/lerobot/jjjff/paraflex-seperate -->


python examples/lekiwi/record_real.py --tasks "Grab the screw" "Pick up the tool" "Grasp the marker" "Place the screw in the green box" "Place the tool in the blue box" "Place the marker in the white bin" --ip 192.168.0.17 --repo-id jjjff/lekiwi-all --leader-port=/dev/ttyACM0 --num-episodes 100 --leader-port=/dev/ttyACM0 --resume --root ~/.cache/huggingface/lerobot/jjjff/lekiwi-all

# own menu: --tasks "Grab the red cube" "Grab the blue cube" "Put the cube in the basket"

Rollout (PC, start the RPi host first; arm moves as soon as the model loads, Ctrl+C to stop):
# ACT
lerobot-rollout --strategy.type=base --policy.path=jjjff/act_lekiwi_grab_cube --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the cube" --duration=30 --display_data=true
# SmolVLA (--rename_map required; add --inference.type=rtc if motion is choppy)
lerobot-rollout --strategy.type=base --policy.path=jjjff/smolvla_lekiwi_grab_cube --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the cube" --duration=30 --display_data=true
# local checkpoint instead of the Hub: --policy.path=outputs/train/<act|smolvla>_lekiwi_grab_cube/checkpoints/<005000|010000|015000|last>/pretrained_model
# GR00T N1.7 (raw Isaac-GR00T checkpoint, so its own script; waits for Enter before moving; base held still; ~10.3 GB GPU)
python examples/lekiwi/run_groot.py --ckpt ~/Downloads/checkpoint-25000 --ip 192.168.0.17 --task "Grab the cube" --duration 30 --display
# checkpoint-30000 (Hub: Maxwell-HSU/lekiwi-grab-cube-n17-cotrain): --ckpt ~/.cache/huggingface/hub/models--Maxwell-HSU--lekiwi-grab-cube-n17-cotrain/snapshots/*/checkpoint-30000

# paraflex models (--task must be exactly "Grab the screw", "Pick up the tool" or "Grab the cube")
# pick a checkpoint with --policy.pretrained_revision=step-005000 / step-010000 / ... (default: last)
# SmolVLA, full fine-tune (RTC on: without it the arm jerks back and forth between chunks)
lerobot-rollout --strategy.type=base --policy.path=jjjff/smolvla_paraflex_unfrozen --inference.type=rtc --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the screw" --duration=30 --display_data=true
# still choppy: --inference.rtc.execution_horizon=20
# GR00T N1.7, LeRobot format (no --rename_map; --policy.dtype=bfloat16 required, the saved fp32 runs out of GPU memory; ~10 GB peak)
lerobot-rollout --strategy.type=base --policy.path=jjjff/groot_paraflex --policy.dtype=bfloat16 --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the screw" --duration=30 --display_data=true
# stutters every ~0.5 s: add --inference.type=rtc
# π₀.₅ (no --rename_map; saved in bfloat16, PaliGemma tokenizer needs the HF login; first run downloads ~8.8 GB)
lerobot-rollout --strategy.type=base --policy.path=jjjff/pi05_paraflex --inference.type=rtc --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the screw" --duration=30 --display_data=true

# Data-viz
To use it:
~/lerobot-viz-local/start.sh
Then open http://localhost:3000/<org>/<dataset>/episode_0, for example http://localhost:3000/jjjff/paraflex-seperate/episode_0. Press Ctrl+C to stop it.
# Visual-servo demo (OWL + pi0.5, PC; start the RPi host first; put the LeKiwi at the arena centre: that spot is the odometry origin it returns to)
# needs examples/lekiwi/controller/configs/local.yaml (gitignored):
#   real: {remote_ip: 192.168.50.96, safety: false, motion: {enabled: true, gripper_enabled: true, gripper_range: [0, 100], arm_enabled: true, arm_max_step_deg: null}}
# safety: false = no runtime checks at all (no clamps, no stale-link disarm): keep a hand at the power switch
cd examples/lekiwi/controller
# full mission: --video saves mp4s to logs/servo/<time>/, --gui = native RTC knobs, --display_data true = Rerun with the OWL boxes; add --step to wait for Enter before every phase, --judge haiku to let Claude check each grab (needs ANTHROPIC_API_KEY)
python scripts/run_servo.py --arm --policy /home/maxwell/fast/lerobot/outputs/train/pi05_comp382_total/checkpoints/007000/pretrained_model --video --gui --display_data true
# with the Claude judge (v2) and the web dashboard (http://localhost:8765, this machine only): checks every grab and place (a fallen item goes back on the map) and looks over the last sweep before the mission ends; needs ANTHROPIC_API_KEY in this shell; --judge-usd = spend cap for the run (~10 calls, well under 0.01 USD with haiku); the push watch is off with a judge
export ANTHROPIC_API_KEY=<your key>
python scripts/run_servo.py --arm --policy /home/maxwell/fast/lerobot/outputs/train/pi05_comp382_total/checkpoints/007000/pretrained_model --video --gui --dashboard --judge haiku --judge-usd 1
# camera delay of a --video run (front frame vs odometry; 2026-12-09: 30 ms)
python scripts/measure_lag.py logs/servo/<stamp>
# VLA only, base still (tune the RTC knobs; logs in logs/tune_vla/)
python scripts/tune_vla.py --policy /home/maxwell/fast/lerobot/outputs/train/pi05_comp382_total/checkpoints/007000/pretrained_model --task markers
# --policy must be an absolute path (or a Hub id): a relative path that does not exist is sent to the Hub
