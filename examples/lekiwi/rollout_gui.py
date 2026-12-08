"""Tk GUI for the LeKiwi: run a policy with `lerobot-rollout --interactive=true` (RTC) and drive the base from the
keyboard at the same time.
- Pick a checkpoint and press Load once (pi0.5: ~1 min); Start / Set instruction / Reset then need no reload (they
  are the rollout's own /start, /subtask, /reset). Loading another checkpoint restarts the rollout.
- Base: keys are read globally (also while the rerun window or any other window has focus): hold W/S forward/back,
  A/D left/right, Q/E rotate, 1/2/3 speed, Space stop. Untick "keyboard drive" to type elsewhere; typing in this
  GUI's own text boxes never drives. Works while the policy runs (the keys replace the policy's base velocities) and while it is idle (the arm keeps
  its last target). The rollout runs this file with --child: a LeKiwiClient subclass reads the keys from localhost
  UDP, so there is still one robot connection. Without key packets for 0.3 s the base command is zero.
  cd ~/fast/lerobot && ~/data/miniconda3/envs/lerobot/bin/python rollout_gui.py
  ... rollout_gui.py --dry-run <checkpoint>   prints the rollout command and exits"""
import glob, json, os, queue, socket, subprocess, sys, threading, time

LEROBOT = os.path.expanduser("~/fast/lerobot")
TASKS = ["Grab the screw", "Place the screw in the green box", "Pick up the tool", "Place the tool in the blue box",
         "Grasp the marker", "Place the marker in the white bin"]
CAM = {"type": "opencv", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}
IP, ID = "192.168.50.96", "rll_lekiwi"  # defaults; both editable in the GUI
CAMERAS = ("--robot.cameras=" + json.dumps({"front": {**CAM, "index_or_path": "/dev/video0"},
                                          "wrist": {**CAM, "index_or_path": "/dev/video2"}}))
# SmolVLA checkpoints expect camera1/camera2; pi0.5 ones were trained on front/wrist directly
RENAME = json.dumps({"observation.images.front": "observation.images.camera1",
                     "observation.images.wrist": "observation.images.camera2"})
KB_PORT = 50555  # localhost UDP: GUI -> rollout child, base velocities
SPEEDS = [(0.1, 30.0), (0.2, 60.0), (0.3, 90.0)]  # (m/s, deg/s), the LeKiwiClient speed levels
KEYS = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "q": (0, 0, 1), "e": (0, 0, -1)}
ZERO = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}


def base_velocity(held, level):
    xy, th = SPEEDS[level]
    s = [sum(KEYS[k][i] for k in held if k in KEYS) for i in range(3)]
    return {"x.vel": s[0] * xy, "y.vel": s[1] * xy, "theta.vel": s[2] * th}


def checkpoints():
    return sorted(os.path.relpath(p, LEROBOT) for p in glob.glob(f"{LEROBOT}/outputs/train/*/checkpoints/[0-9]*/pretrained_model"))


def command(ckpt, task, display, ip=IP, robot_id=ID):
    cmd = [sys.executable, os.path.abspath(__file__), "--child", "--strategy.type=base", f"--policy.path={ckpt}",
           "--inference.type=rtc", "--interactive=true", "--duration=0", f"--task={task}",
           f"--display_data={str(display).lower()}", "--robot.type=lekiwi_client_kb", f"--robot.remote_ip={ip}",
           f"--robot.id={robot_id}", CAMERAS]
    feats = json.load(open(os.path.join(LEROBOT, ckpt, "config.json")))["input_features"]
    if "observation.images.camera1" in feats:
        cmd.append(f"--rename_map={RENAME}")
    return cmd


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.proc, self.lines = root, None, queue.Queue()
        self.keys, self.level, self.typing, self.moved_at = {}, 0, set(), 0.0  # keys: name -> (pressed, time)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        root.title("LeKiwi rollout")
        f = ttk.Frame(root, padding=8); f.pack(fill="both", expand=True)
        ttk.Label(f, text="Checkpoint").grid(row=0, column=0, sticky="w")
        self.ck = ttk.Combobox(f, values=checkpoints(), width=90)
        self.ck.grid(row=0, column=1, columnspan=4, sticky="we")
        pi05 = [c for c in self.ck["values"] if "pi05" in c]
        self.ck.set(pi05[-1] if pi05 else "")
        self.display = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="display (rerun)", variable=self.display).grid(row=1, column=1, sticky="w")
        ttk.Button(f, text="Load", command=self.load).grid(row=1, column=2)
        ttk.Label(f, text="Instruction").grid(row=2, column=0, sticky="w")
        self.task = ttk.Combobox(f, values=TASKS, width=60); self.task.set(TASKS[0])
        self.task.grid(row=2, column=1, sticky="we")
        ttk.Button(f, text="Set instruction", command=lambda: self.send(f"/subtask {self.task.get()}")).grid(row=2, column=2)
        for i, (name, line) in enumerate([("Start", "/start"), ("Reset (go home)", "/reset"), ("Stop rollout", "/stop")]):
            ttk.Button(f, text=name, command=lambda l=line: self.send(l)).grid(row=3, column=1 + i, sticky="w")
        self.status = ttk.Label(f, text="not loaded"); self.status.grid(row=4, column=0, columnspan=5, sticky="w")
        self.drive_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="keyboard drive (global)", variable=self.drive_on).grid(row=5, column=0, sticky="w")
        self.pad = tk.Label(f, text="", font=("monospace", 12), relief="groove", height=2, bg="#eeeeee")
        self.pad.grid(row=5, column=1, columnspan=4, sticky="we", pady=4)
        self.log = tk.Text(f, height=22, width=120); self.log.grid(row=6, column=0, columnspan=5, sticky="nsew")
        r = ttk.Frame(f); r.grid(row=7, column=0, columnspan=5, sticky="w")
        ttk.Label(r, text="Robot IP").pack(side="left"); self.ip = ttk.Entry(r, width=16); self.ip.insert(0, IP); self.ip.pack(side="left")
        ttk.Label(r, text="  Robot id").pack(side="left"); self.rid = ttk.Entry(r, width=16); self.rid.insert(0, ID); self.rid.pack(side="left")
        ttk.Label(r, text="  (used at the next Load)").pack(side="left")
        # typing in this GUI's own text boxes never drives (focus tracked by events: focus_get() fails on dropdowns)
        for w in (self.ck, self.task, self.ip, self.rid):
            w.bind("<FocusIn>", lambda e, w=w: self.typing.add(w), add="+")
            w.bind("<FocusOut>", lambda e, w=w: self.typing.discard(w), add="+")
        for w in (self.ck, self.task):  # picking from a dropdown is not typing: hand focus back so driving resumes
            w.bind("<<ComboboxSelected>>", lambda e: self.root.focus_set(), add="+")
        try:
            from pynput import keyboard
            self.listener = keyboard.Listener(on_press=self.press, on_release=self.release); self.listener.start()
        except Exception as e:  # e.g. no X11: the GUI still runs the policy, only driving is off
            self.listener = None; self.lines.put(f"[global keyboard unavailable: {e}]\n")
        f.rowconfigure(6, weight=1); f.columnconfigure(1, weight=1)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.pump); root.after(33, self.drive_tick)

    # ---- base keyboard ----
    @staticmethod
    def key_name(key):  # pynput key -> "w", "1", "space", ...
        c = getattr(key, "char", None)
        return c.lower() if c else getattr(key, "name", None)

    def press(self, key):  # pynput thread: only plain assignments here
        k = self.key_name(key)
        if k in ("1", "2", "3"):
            self.level = int(k) - 1
        elif k == "space":
            self.keys = {}
        elif k in KEYS:
            self.keys[k] = (True, time.monotonic())

    def release(self, key):
        k = self.key_name(key)
        if k in KEYS:
            self.keys[k] = (False, time.monotonic())

    def held(self):  # X11 auto-repeat sends release+press pairs: a key counts as held for 50 ms after its release
        now = time.monotonic()
        return {k for k, (down, t) in list(self.keys.items()) if down or now - t < 0.05}

    def drive_tick(self):
        on = self.drive_on.get() and not self.typing and self.listener is not None
        vel = base_velocity(self.held(), self.level) if on else ZERO
        if any(vel.values()):
            self.moved_at = time.monotonic()
        # send while driving and 0.5 s after, so the robot gets explicit zeros; otherwise stay quiet so the
        # rollout behaves exactly like plain lerobot-rollout
        if time.monotonic() - self.moved_at < 0.5:
            self.udp.sendto(json.dumps(vel).encode(), ("127.0.0.1", KB_PORT))
        self.pad.config(bg="#d8f0d8" if on else "#eeeeee", text=(
            f"DRIVE ON  speed {self.level + 1}  keys {''.join(sorted(self.held())) or '-'}   "
            f"x {vel['x.vel']:+.2f} m/s  y {vel['y.vel']:+.2f} m/s  rot {vel['theta.vel']:+.0f} deg/s\n"
            "W/S forward/back, A/D left/right, Q/E rotate, 1/2/3 speed, Space stop — works in any window" if on else
            "keyboard drive OFF" + (" (typing in a text box)" if self.typing else "")))
        self.root.after(33, self.drive_tick)

    # ---- rollout process ----
    def load(self):
        self.end()
        cmd = command(self.ck.get(), self.task.get(), self.display.get(), self.ip.get().strip(), self.rid.get().strip())
        self.lines.put("$ " + " ".join(cmd) + "\n")
        self.proc = subprocess.Popen(cmd, cwd=LEROBOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self.read, args=(self.proc,), daemon=True).start()
        self.status.config(text=f"loading {self.ck.get()} (pi0.5 takes ~1 min) — press Start when the log says ready")

    def read(self, proc):
        for line in proc.stdout:
            self.lines.put(line)
        self.lines.put(f"[rollout exited with code {proc.wait()}]\n")

    def send(self, line):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.write(line + "\n"); self.proc.stdin.flush()
            self.lines.put(f"> {line}\n")
        else:
            self.lines.put("[no rollout running — press Load]\n")

    def end(self):  # stop the current rollout cleanly, kill it if it hangs
        if self.proc and self.proc.poll() is None:
            self.send("/stop")
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
        self.proc = None

    def pump(self):
        while not self.lines.empty():
            self.log.insert("end", self.lines.get()); self.log.see("end")
        if self.proc and self.proc.poll() is None:
            self.status.config(text=f"running: {self.ck.get()}")
        self.root.after(100, self.pump)

    def close(self):
        if self.listener:
            self.listener.stop()
        self.end(); self.root.destroy()


if __name__ == "__main__" and sys.argv[1:2] == ["--child"]:
    # Rollout child: LeKiwiClient whose base velocities come from the GUI keys. Defined at module level so that
    # lerobot's make_device_from_device_class finds KbLeKiwiClient next to KbLeKiwiClientConfig in __main__.
    from dataclasses import dataclass
    from lerobot.robots import RobotConfig
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    @RobotConfig.register_subclass("lekiwi_client_kb")
    @dataclass
    class KbLeKiwiClientConfig(LeKiwiClientConfig):
        kb_port: int = KB_PORT

    class KbLeKiwiClient(LeKiwiClient):
        config_class = KbLeKiwiClientConfig
        name = "lekiwi_client"

        def connect(self):
            super().connect()
            self._lock, self._kb, self._kb_t, self._arm, self._last_send = threading.Lock(), dict(ZERO), 0.0, None, 0.0
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.bind(("127.0.0.1", self.config.kb_port)); self._sock.setblocking(False)
            threading.Thread(target=self._idle_loop, daemon=True).start()

        def _keys(self):  # latest key velocities; zero when the GUI has not sent any for 0.3 s
            with self._lock:
                try:
                    while True:
                        self._kb, self._kb_t = json.loads(self._sock.recv(256)), time.monotonic()
                except BlockingIOError:
                    pass
                return dict(self._kb) if time.monotonic() - self._kb_t < 0.3 else dict(ZERO)

        def get_observation(self):
            obs = super().get_observation()
            if self._arm is None:
                self._arm = {k: float(v) for k, v in obs.items() if k.startswith("arm_") and k.endswith(".pos")}
            return obs

        def send_action(self, action):  # policy / rollout actions: base velocities replaced by the keys
            action = {**action, **self._keys()}
            self._arm = {k: float(v) for k, v in action.items() if k.startswith("arm_") and k.endswith(".pos")}
            self._last_send = time.monotonic()
            with self._lock:
                return super().send_action(action)

        def _idle_loop(self):  # rollout idle (not started / after reset): send the keys with the last arm target
            while self.is_connected:
                time.sleep(1 / 30)
                vel = self._keys()
                if time.monotonic() - self._last_send > 0.1 and self._arm and time.monotonic() - self._kb_t < 0.5:
                    with self._lock:
                        LeKiwiClient.send_action(self, {**self._arm, **vel})

    from lerobot.scripts.lerobot_rollout import main
    sys.argv = ["lerobot-rollout", *sys.argv[2:]]
    main()
elif __name__ == "__main__":
    if sys.argv[1:2] == ["--dry-run"]:
        print(" ".join(command(sys.argv[2], TASKS[0], True)))
    else:
        import tkinter as tk
        App(root := tk.Tk()); root.mainloop()
