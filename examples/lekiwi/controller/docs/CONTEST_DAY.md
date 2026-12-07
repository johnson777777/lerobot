# Contest day: Thor setup → scripted contest demo

Everything from a fresh Thor to the `contest` mission (scripted route, SmolVLA picks and places), in order.
Commands are one per line; run them as written. Written 2026-12-08 ~02:00, after the last lab test runs (evening of 2026-12-07).

**Architecture:** the Pi on the robot runs only the stock `lekiwi_host`, the same as in the lab. The controller and SmolVLA
run on Thor, connected to the Pi over the network. The host serves **one** client: close any teleop, record, dashboard or
probe before you start a mission.

Last full lab run (2026-12-07 20:55, `logs/full_2055.txt` on the lab PC): 4 sorted, 3 given up, 492 s, finished the route.

---

## 0. 2026-12-08, before the setup (dev work)

- [ ] **Add RTC to the controller's SmolVLA runner** (`src/lekiwi_control/skills/smolvla.py`). It currently plays 50-action
      chunks one after another, with no blending and a pause at every new chunk (about every 1.7 s). Port lerobot's RTC
      inference (`lerobot-rollout --inference.type=rtc`), make it a config switch (off by default until tested), test it in
      the paraflex sim, then on the real robot with `--step`.
      To compare RTC with the plain chunks on this checkpoint today, the standalone rollout already has it
      (`Note.md`, the `lekiwi-final-smolvla-real` line with `--inference.type=rtc`).

## 1. Bring / copy before leaving the lab

- [ ] LeKiwi + Pi + batteries/charger; leader arm (SO-101) + its USB cable (for data collection); tape measure + floor tape.
- [ ] **Our own Wi-Fi router** (the lab one): the Pi joins it automatically, and its address stays `192.168.0.17`.
      Without it, the Pi has to be put on the venue Wi-Fi (needs a screen/keyboard on the Pi, or SSH over Ethernet).
- [ ] USB drive with:
  - the leader calibration `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/rll_leader_arm.json`
  - (backup if venue internet is slow) the model caches:
    `~/.cache/huggingface/hub/models--Maxwell-HSU--lekiwi-final-smolvla-real` and
    `~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct`
  - this PC's `examples/lekiwi/controller/configs/local.yaml` (gitignored; contents also in step 9 below)
- [ ] A Hugging Face token (for downloads if a repo is gated, and for pushing recorded data).

```bash
# on the lab PC: copy calibration + models to the USB drive (adjust /media/... to the drive)
USB=/media/$USER/<drive>
mkdir -p $USB/lekiwi/hub $USB/lekiwi/calibration
cp ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/rll_leader_arm.json $USB/lekiwi/calibration/
cp -rL ~/.cache/huggingface/hub/models--Maxwell-HSU--lekiwi-final-smolvla-real $USB/lekiwi/hub/
cp -rL ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct $USB/lekiwi/hub/
cp ~/lerobot/examples/lekiwi/controller/configs/local.yaml $USB/lekiwi/
```

## 2. Check the Thor

```bash
uname -m                      # aarch64
cat /etc/nv_tegra_release     # JetPack / L4T version
nvidia-smi                    # GPU visible, CUDA version (JetPack 7 = CUDA 13)
df -h ~                       # ~20 GB free is plenty (env ~10 GB, models ~3 GB)
sudo apt update && sudo apt install -y git git-lfs build-essential
sudo usermod -aG dialout $USER   # leader arm serial port (log out and back in afterwards)
```

## 3. Conda (Miniforge, aarch64)

```bash
cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash
exec bash
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y -c conda-forge ffmpeg
```

## 4. Clone the repo

The fork is public: no login needed to clone.

```bash
cd ~
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/johnson777777/lerobot.git
cd ~/lerobot
git checkout lekiwi-real-dry-run
git log --oneline -3          # newest commit: the one with this file
```

(`GIT_LFS_SKIP_SMUDGE=1` skips the LFS files: they are simulation assets and test data, not needed on the real robot.)

## 5. PyTorch for Thor (install BEFORE lerobot)

Thor needs an aarch64 CUDA 13 build of PyTorch; the default PyPI wheel may be CPU-only on aarch64.

```bash
conda activate lerobot
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # checked: has aarch64 cp312 wheels (torch 2.14.1)
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Must print `True` and the Thor GPU. If not (no cu130 aarch64 wheel for this JetPack), use NVIDIA's Jetson wheels instead:
`pip install torch torchvision --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130` and check again
(this URL is NOT verified: if it fails, look up "Jetson AI Lab pypi Thor" for the current one).
lerobot needs `torch>=2.7,<2.16`.

## 6. lerobot + the controller

```bash
cd ~/lerobot
pip install -e ".[smolvla,lekiwi,core_scripts]"   # core_scripts = dataset + hardware + viz (recording, step 14)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # still the CUDA build? if pip replaced it, redo step 5
pip install -e examples/lekiwi/controller
pip install pytest httpx anyio
cd ~/lerobot/examples/lekiwi/controller
python -m pytest -q           # fast tests: no robot, no sim, no GPU
```

## 7. Models

Online:

```bash
hf auth login                 # paste the HF token
hf download Maxwell-HSU/lekiwi-final-smolvla-real --include "checkpoint-030000/*"
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct
```

Offline (from the USB drive instead):

```bash
mkdir -p ~/.cache/huggingface/hub
cp -r /media/$USER/<drive>/lekiwi/hub/* ~/.cache/huggingface/hub/
```

Check the checkpoint and time inference on Thor (no robot connection):

```bash
cd ~/lerobot/examples/lekiwi/controller
python scripts/check_vla_checkpoint.py
python scripts/check_vla_checkpoint.py --load       # prints time per chunk: note it (lab PC: 5070 Ti)
```

## 8. Network and the Pi

```bash
# Thor on the same Wi-Fi as the robot (our router), then:
ping -c 5 lekiwi.local        # or the Pi's IP; want a few ms, not 100+
ssh robot@lekiwi.local
```

On the Pi (in the ssh session):

```bash
hostname -I                   # the Pi's IP -> real.remote_ip in step 9
python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600 --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}'
```

## 9. `configs/local.yaml` on Thor (gitignored: create it by hand or copy it from the USB drive)

```bash
cd ~/lerobot/examples/lekiwi/controller
cat > configs/local.yaml <<'EOF'
# Machine-specific settings (gitignored, never commit). Deep-merged over default.yaml.
real:
  remote_ip: 192.168.0.17     # the Pi's IP from step 8
  motion:
    enabled: false            # gates: set all three true only for a supervised run at the robot
    gripper_enabled: false
    gripper_range: [2, 60]
    arm_enabled: false
  odom_scale: {x: 0.992, y: 1.028, theta: 1.0}   # creep test 2026-12-07 (same robot)
paths: {slots: configs/slots_contest.yaml}
EOF
```

## 10. Link check (read-only, sends nothing)

```bash
python scripts/probe_real.py --ip 192.168.0.17 --seconds 10
```

Want about **30 Hz**; arming needs ≥ 25 Hz. If it's lower: move the router closer, check that no other client is connected,
check the ping.

## 11. Lay out the scene (`configs/slots_contest.yaml`)

- Mark the centre spot. The robot starts there **facing the blue marker** (= heading 0), arm in the rest/home pose.
- 10 seats on one ring, **49 cm from the robot's centre**, **36° apart, going clockwise** (to the robot's right):

| Angle (clockwise) | Seat |
|---|---|
| 0° (straight ahead) | blue marker — first item |
| 36° | **white bin** |
| 72° | red marker |
| 108° | Phillips screwdriver |
| 144° | **blue box** |
| 180° (directly behind) | slotted screwdriver |
| 216° | box cutter |
| 252° | screw 1 |
| 288° | **green box** |
| 324° | screw 2 — last item (drop it from `script.order` if 8 min is too short) |

Route: item → its container → next item, back to the centre only at the end. A person at the power switch.

## 12. Dry run of the contest route (gripper only, no VLA)

Set `motion.enabled: true` and `gripper_enabled: true` in `configs/local.yaml`, then:

```bash
cd ~/lerobot/examples/lekiwi/controller
mkdir -p logs                 # gitignored: does not exist on a fresh clone, tee needs it
python scripts/run_mission.py --env real --mission dry_contest --slots configs/slots_contest.yaml --arm --video logs/dry_$(date +%H%M).mp4 --camera front 2>&1 | tee logs/dry_$(date +%H%M).txt
```

Check the robot reaches every seat. If the seats are off, fix the layout (or `slots_contest.yaml`) before VLA runs.

## 13. The contest demo

Also set `arm_enabled: true` in `configs/local.yaml`, then:

```bash
cd ~/lerobot/examples/lekiwi/controller
mkdir -p logs
python scripts/run_mission.py --env real --mission contest --slots configs/slots_contest.yaml --policy smolvla --arm --video logs/contest_$(date +%H%M).mp4 --camera front,wrist 2>&1 | tee logs/contest_$(date +%H%M).txt
```

- Type `ARM` when asked. Runs unattended, 8-minute limit, a failed pick/place is skipped and it carries on.
- **All flags go before `2>&1 | tee ...`** (anything after the `|` goes to `tee`: "tee: unrecognized option").
- Output: `logs/contest_HHMM_front.mp4`, `logs/contest_HHMM_wrist.mp4` (10 fps), `logs/contest_HHMM.txt`.
  `--video` on the real robot was first used 2026-12-08: the recorder runs on the side, so if it fails you lose the video,
  not the run. Check the mp4s after the first rehearsal.
- Ctrl+C stops the base and disarms. Add `--step` to confirm every step by hand (rehearsal).

Afterwards: set the three motion gates in `configs/local.yaml` back to `false`.

## 14. If possible: collect data at the venue

New light, table and background differ from the lab: a few dozen demos there can help a quick fine-tune.

```bash
# leader calibration (from the USB drive)
mkdir -p ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader
cp /media/$USER/<drive>/lekiwi/calibration/rll_leader_arm.json ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/
ls /dev/ttyACM*               # leader arm port (usually /dev/ttyACM0)
cd ~/lerobot
python examples/lekiwi/record_real.py --tasks "Grab the screw" "Pick up the tool" "Grasp the marker" "Place the screw in the green box" "Place the tool in the blue box" "Place the marker in the white bin" --ip 192.168.0.17 --repo-id jjjff/lekiwi-venue --leader-port=/dev/ttyACM0 --num-episodes 50
```

- Task sentences must be exactly these six (the same as `jjjff/lekiwi-all` and `configs/categories.yaml`).
- Record into a **new** repo id (`jjjff/lekiwi-venue`), not into `lekiwi-all`. `--resume` continues a session; `--push`
  uploads at the end (private).
- Start each demo from the same pose the controller uses: robot at the pick distance, arm home.
- The Pi host serves one client: no mission running while recording.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `tee: unrecognized option '--video'` | flags after the pipe: put them before `2>&1 \| tee` |
| `cannot arm` / link below 25 Hz | Wi-Fi: router closer, nothing else connected to the host, check ping |
| Arm hitches every ~1.7 s during picks | new chunk inference (no RTC yet; section 0) |
| `torch.cuda.is_available()` False | pip replaced the CUDA torch: redo step 5 |
| Pi host exits after an hour | `--host.connection_time_s=3600`: restart it, or raise the value |
