"""Terminal version of the Claude auto sorting (no GUI): loads the VLA, connects to the LeKiwi, and lets Claude drive
the base and choose the VLA instructions. Every step is printed: where it moves, which instruction it sends, why.
  export ANTHROPIC_API_KEY=...
  cd ~/fast/lerobot && ~/data/miniconda3/envs/lerobot/bin/python examples/lekiwi/auto_run.py [checkpoint] [--ip IP] [--id ID]
Without a checkpoint it lists every local weight (with its hold-out score when one exists) and asks which to use.
The rerun viewer opens with the camera images (--no-display to skip it).
Stop: Ctrl+C here, or press Space / W A S D Q E in any window (the arm holds its pose).
It continues by itself after every pause (nothing found, grasp failed 3 times, ...); only after you stop it or the
budget is used up it waits for Enter. outputs/auto_run_<time>/ keeps the rollout log and, for every Claude decision,
the two camera frames + the answer (decisions.txt); the Claude spend is added to the GUI's credit file."""
import argparse, json, os, subprocess, sys, threading, time

import rollout_gui as g
from auto_pilot import MODELS, AutoPilot

SHOW = ("Paused", "Rollout running", "Robot reset", "FAILED", "failed", "Error", "Traceback", "exited")  # child lines worth printing

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint", nargs="?", help="path under ~/fast/lerobot; omit to choose from a list")
ap.add_argument("--ip", default=g.IP); ap.add_argument("--id", default=g.ID)
ap.add_argument("--no-display", action="store_true", help="do not open the rerun viewer (camera images)")
ap.add_argument("--model", choices=["sonnet", "haiku"], default="sonnet", help="Claude model (sonnet: smarter; haiku: ~20x cheaper)")
ap.add_argument("--max-credit", type=float, default=5.0, help="max Claude spend in USD for this run (default 5)")
args = ap.parse_args()
EVAL = os.path.expanduser("~/data/c_tw_robot/outputs")  # hold-out eval results (arm MAE deg, gripper MAE %), optional


def score(ck):  # outputs/train/<run>/checkpoints/<step>/pretrained_model -> (arm, gripper) or None
    run, step = ck.split("/")[2], ck.split("/")[4]
    f = (f"{EVAL}/pi05_comp/eval/pi05_total_{step}.json" if run.startswith("pi05") else
         f"{EVAL}/smolvla_local/eval/{run.removesuffix('_b64')}_{step}.json")
    try:
        a = list(json.load(open(f)).values())[0]["per_task"]["all"]
        return a["arm_mean_deg"], a["mae"]["gripper"]
    except (OSError, ValueError, KeyError, IndexError):
        return None


if not args.checkpoint:
    cks = g.checkpoints()
    scores = [score(c) for c in cks]
    best = min((i for i, sc in enumerate(scores) if sc and "pi05" in cks[i]), key=lambda i: scores[i][0], default=len(cks) - 1)
    print("可用的 weight（hold-out 誤差，越低越好）:")
    for i, (c, sc) in enumerate(zip(cks, scores)):
        print(f"{'★' if i == best else ' '} {i:2d}  {c.split('/')[2]:28s} {c.split('/')[4]}   "
              + (f"手臂 {sc[0]:.2f}°  夾爪 {sc[1]:.1f}%" if sc else "（沒有分數）"))
    while True:
        pick = input(f"選編號（Enter = ★ {best}）> ").strip()
        if not pick or (pick.isdigit() and int(pick) < len(cks)):
            break
        print(f"請輸入 0–{len(cks) - 1}")
    args.checkpoint = cks[int(pick) if pick else best]

os.makedirs(f"{g.LEROBOT}/outputs", exist_ok=True)
rundir = f"{g.LEROBOT}/outputs/auto_run_{time.strftime('%Y%m%d_%H%M%S')}"  # rollout.log + every Claude decision
os.makedirs(rundir); logpath = f"{rundir}/rollout.log"
proc = subprocess.Popen(g.command(args.checkpoint, g.TASKS[0], not args.no_display, args.ip, args.id), cwd=g.LEROBOT, stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
ready, banner, lock = threading.Event(), threading.Event(), threading.Lock()  # banner: the rollout is up
try:
    cred = json.load(open(g.CREDIT_FILE))
except (OSError, ValueError):
    cred = {"balance": None, "spent": 0.0}


def money(pilot):
    spent = cred["spent"] + pilot.spent
    return (f"本次 ${pilot.spent:.4f}/上限 ${pilot.max_credit:.2f}"
            + ("" if cred["balance"] is None else f", 帳戶剩 ≈${cred['balance'] - spent:.2f}"))


def say(text):
    print(f"{time.strftime('%H:%M:%S')} [{money(pilot)}] {text}", flush=True)


def read():
    with open(logpath, "w") as log:
        for line in proc.stdout:
            log.write(line); log.flush()
            if "robot will NOT move" in line:
                banner.set(); ready.set()
            if any(k in line for k in SHOW):
                print(f"{time.strftime('%H:%M:%S')}   (rollout) {line.rstrip()}", flush=True)
    ready.set()


def send(line):
    if proc.poll() is None:
        with lock:
            proc.stdin.write(line + "\n"); proc.stdin.flush()


pilot = AutoPilot(send, say, g.KB_PORT)
pilot.max_credit = args.max_credit; pilot.model = MODELS[args.model]; pilot.save_dir = rundir
threading.Thread(target=read, daemon=True).start()
print(f"載入 {args.checkpoint}（pi0.5 約 1 分鐘）… Claude: {pilot.model}，log: {logpath}", flush=True)
while not ready.wait(0.5) and proc.poll() is None:  # the rerun viewer keeps stdout open: also watch the process
    pass
if not banner.is_set():
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.terminate()
    err = [l.strip() for l in open(logpath) if "Error" in l][-1:]
    sys.exit(f"rollout 沒有啟動成功（{err[0] if err else 'code ' + str(proc.returncode)}）— 完整 log: {logpath}")


def on_key(key):  # emergency stop from any window
    k = getattr(key, "char", None) or getattr(key, "name", None)
    if k and k.lower() in (*g.KEYS, "space") and pilot.running():
        pilot.stop("按鍵停止")


try:  # needs an X display; over plain SSH only Ctrl+C stops
    from pynput import keyboard
    keyboard.Listener(on_press=on_key).start()
except Exception as e:
    print(f"（沒有畫面，按鍵停止不可用，用 Ctrl+C 停: {e.__class__.__name__}）", flush=True)
try:
    while proc.poll() is None:
        pilot.start()
        while pilot.running():
            time.sleep(0.2)
        if pilot.done:  # a full turn found nothing left on the mat
            break
        if pilot.operator_stop or pilot.spent >= pilot.max_credit:  # you stopped it, or the budget is used up
            input(f"\n已暫停（{pilot.summary()}）。Enter = 繼續，Ctrl+C = 結束 > ")
        else:
            say(f"{pilot.summary()} — 3 秒後自動繼續（Ctrl+C 或空白鍵停）"); time.sleep(3)
except (KeyboardInterrupt, EOFError):
    print("\n結束中…", flush=True)
finally:
    pilot.stop("結束"); time.sleep(0.5)
    os.makedirs(os.path.dirname(g.CREDIT_FILE), exist_ok=True)
    json.dump({**cred, "spent": cred["spent"] + pilot.spent}, open(g.CREDIT_FILE, "w"))
    send("/stop")
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.terminate()
    print(f"\n===== 已結束：{pilot.summary()}（advisor {pilot.advisor_calls} 次）=====", flush=True)
