#!/usr/bin/env python

# Inference GUI for the REAL LeKiwi: pick model weights, load them once, then click one of the six
# lekiwi-all tasks to run it. The policy and the robot stay connected between tasks, so switching
# task needs no reload; clicking another task while one runs re-instructs the policy mid-run.
# It drives the same rollout code as lerobot-rollout (base strategy, through RolloutController).
#
# 1. On the Pi, start the host (command in lekiwi_setup.HOST_COMMAND).
# 2. On the PC:
#      python examples/lekiwi/inference_gui.py
#      python examples/lekiwi/inference_gui.py --ip 192.168.0.17
#
# Weights: pick a model from the list (LeRobot checkpoints in the local Hugging Face cache and the
# jjjff/* models on the Hub), or type a Hub repo id / local folder, or use "Browse...". "Checkpoint"
# lists the checkpoint-* folders (or checkpoints/<step>/pretrained_model) of a local model, or the
# branches (main, step-*) of a Hub model. SmolVLA's camera names and GR00T's bfloat16 are set for you.
# The Rerun viewer (cameras, state, actions) opens on Load; untick "Rerun viewer" before Load to skip it.
#
# Keys: 1-6 run a task, Esc = Stop: the policy stops and the arm moves back to the pose it had at Load.
# Unload and closing the window also move the arm back, then disconnect. Ctrl+C in the terminal = close.

import argparse
import json
import logging
import queue
import shlex
import signal
import sys
import threading
import tkinter as tk
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, font as tkfont, scrolledtext, ttk

import zmq
from huggingface_hub import HfApi, constants, hf_hub_download
from lekiwi_setup import CAMERAS, HOST_COMMAND, ROBOT_ID

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401  (registers camera type "opencv")
from lerobot.configs import parser
from lerobot.robots import lekiwi  # noqa: F401  (registers robot type "lekiwi_client")
from lerobot.rollout import (
    LinkedEvent,
    RolloutConfig,
    RolloutController,
    RolloutEvent,
    build_rollout_context,
    create_strategy,
)
from lerobot.utils import init_logging, register_third_party_plugins
from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

# The six lekiwi-all tasks, in button order (two per row). The text is sent to the policy as is.
TASKS = [
    "Grab the screw",
    "Place the screw in the green box",
    "Pick up the tool",
    "Place the tool in the blue box",
    "Grasp the marker",
    "Place the marker in the white bin",
]
# Hub models always offered in the list, besides the LeRobot checkpoints found in the local cache.
HUB_MODELS = [
    "jjjff/smolvla_paraflex",
    "jjjff/smolvla_paraflex_unfrozen",
    "jjjff/groot_paraflex",
    "jjjff/pi05_paraflex",
]
DEFAULT_IP = "192.168.0.17"
SETTINGS_FILE = Path.home() / ".config" / "lekiwi_inference_gui.json"
SMOLVLA_RENAME = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
LOG_LINES = 400

log = logging.getLogger("lekiwi_gui")


# ---------------------------------------------------------------------------
# Weights: where they are and how to load them
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Weights:
    label: str  # shown in the model list
    source: str  # a local folder, or a Hub repo id


def is_policy_dir(folder: Path) -> bool:
    """A LeRobot policy checkpoint: its config plus the saved processor pipeline."""
    return (folder / "config.json").is_file() and (folder / "policy_preprocessor.json").is_file()


def _snapshot(repo_dir: Path) -> Path | None:
    """The cached snapshot of a Hub repo: the one refs/main points to, else the newest."""
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        snap = repo_dir / "snapshots" / ref.read_text().strip()
        if snap.is_dir():
            return snap
    snaps = sorted((repo_dir / "snapshots").glob("*"), key=lambda p: p.stat().st_mtime)
    return snaps[-1] if snaps else None


def find_cached_weights(cache_dir: Path) -> list[Weights]:
    """LeRobot policies in the Hugging Face cache.

    A repo with the policy at its root is loaded by repo id (so its branches can be picked); a repo that
    only holds checkpoint-* folders (no files at the root) is loaded from its cached snapshot folder.
    """
    found = []
    for repo_dir in sorted(cache_dir.glob("models--*")):
        snap = _snapshot(repo_dir)
        if snap is None:
            continue
        repo_id = repo_dir.name.removeprefix("models--").replace("--", "/", 1)
        if is_policy_dir(snap):
            found.append(Weights(repo_id, repo_id))
        elif any(is_policy_dir(d) for d in snap.glob("checkpoint-*")):
            found.append(Weights(f"{repo_id} (local)", str(snap)))
    return found


def model_choices(cache_dir: Path) -> list[Weights]:
    cached = find_cached_weights(cache_dir)
    known = {w.source for w in cached}
    return cached + [Weights(r, r) for r in HUB_MODELS if r not in known]


def local_checkpoints(folder: Path) -> list[str]:
    """Checkpoints under a local folder, oldest first; "." is the folder itself."""
    names = sorted(d.name for d in folder.glob("checkpoint-*") if is_policy_dir(d))
    ckpts = folder / "checkpoints"  # lerobot-train output: checkpoints/<step>/pretrained_model
    if ckpts.is_dir():
        names += sorted(
            f"checkpoints/{d.name}/pretrained_model"
            for d in ckpts.iterdir()
            if is_policy_dir(d / "pretrained_model")
        )
    if is_policy_dir(folder):
        names.insert(0, ".")
    return names


def hub_revisions(repo_id: str) -> list[str]:
    """main first, then the other branches (step-XXXXXX for the jjjff/* models)."""
    refs = HfApi().list_repo_refs(repo_id)
    return ["main", *sorted(b.name for b in refs.branches if b.name != "main")]


def resolve_weights(source: str, checkpoint: str) -> tuple[str, str | None]:
    """The --policy.path value and the Hub revision (None for local folders and for main)."""
    folder = Path(source).expanduser()
    if folder.is_dir():
        return str(folder if checkpoint in ("", ".") else folder / checkpoint), None
    return source, None if checkpoint in ("", "main") else checkpoint


def read_policy_config(policy_path: str, revision: str | None) -> dict:
    local = Path(policy_path) / "config.json"
    path = local if local.is_file() else Path(hf_hub_download(policy_path, "config.json", revision=revision))
    return json.loads(path.read_text())


def policy_overrides(policy_cfg: dict) -> list[str]:
    """Per-model flags the rollout commands in Note.md add by hand."""
    args = []
    features = policy_cfg.get("input_features", {})
    if "observation.images.front" not in features and "observation.images.camera1" in features:
        args.append("--rename_map=" + json.dumps(SMOLVLA_RENAME))  # SmolVLA: front/wrist -> camera1/2
    if policy_cfg.get("type") == "groot":
        args.append("--policy.dtype=bfloat16")  # the saved fp32 weights run out of GPU memory
    return args


def camera_arg() -> str:
    cams = {
        name: {
            "type": "opencv",
            "index_or_path": str(c.index_or_path),
            "width": c.width,
            "height": c.height,
            "fps": c.fps,
            "fourcc": c.fourcc,
            "rotation": c.rotation.value,
        }
        for name, c in CAMERAS.items()
    }
    return "--robot.cameras=" + json.dumps(cams)


def build_args(
    policy_path: str,
    revision: str | None,
    policy_cfg: dict,
    task: str,
    ip: str,
    rtc: bool,
    display: bool,
) -> list[str]:
    """lerobot-rollout arguments for this model and robot; duration 0 = run until stopped."""
    args = ["--strategy.type=base", f"--policy.path={policy_path}"]
    if revision:
        args.append(f"--policy.pretrained_revision={revision}")
    args += policy_overrides(policy_cfg)
    if rtc:
        args.append("--inference.type=rtc")
    args += [
        "--robot.type=lekiwi_client",
        f"--robot.remote_ip={ip}",
        f"--robot.id={ROBOT_ID}",
        camera_arg(),
        f"--task={task}",
        "--duration=0",
        "--play_sounds=false",
        f"--display_data={str(display).lower()}",
    ]
    return args


@parser.wrap()  # reads the annotation below, so no "from __future__ import annotations" in this file
def _parse(cfg: RolloutConfig) -> RolloutConfig:
    return cfg


_argv_lock = threading.Lock()


def parse_config(args: list[str]) -> RolloutConfig:
    """Parse the arguments exactly as lerobot-rollout does (its parser reads sys.argv)."""
    with _argv_lock:
        saved = sys.argv
        sys.argv = [saved[0], *args]
        try:
            return _parse()
        except SystemExit as e:  # the parser exits on a bad argument; keep the GUI alive
            raise ValueError(f"invalid rollout arguments (parser exit {e.code}), see the terminal") from e
        finally:
            sys.argv = saved


# ---------------------------------------------------------------------------
# One loaded model + connected robot
# ---------------------------------------------------------------------------


class Session:
    """Loads the policy, connects the robot and serves a RolloutController on a background thread."""

    def __init__(self, cfg: RolloutConfig, on_event: Callable[[RolloutEvent, object], None]):
        self.cfg = cfg
        if cfg.display_data:
            init_visualization(
                cfg.display_mode, session_name="rollout", ip=cfg.display_ip, port=cfg.display_port
            )
        try:
            self._shutdown = threading.Event()
            self.ctx = build_rollout_context(cfg, LinkedEvent(self._shutdown))  # loads policy, connects robot
            self.strategy = create_strategy(cfg.strategy)
            try:
                self.strategy.setup(self.ctx)
            except BaseException:
                self.strategy.teardown(self.ctx)
                raise
        except BaseException:
            if cfg.display_data:
                shutdown_visualization(cfg.display_mode)
            raise
        self.controller = RolloutController(self.strategy, self.ctx, on_event=on_event)
        self._thread = threading.Thread(target=self.controller.serve, name="rollout-serve", daemon=True)
        self._thread.start()

    def run(self, task: str) -> bool:
        """Switch to the task and start the robot if it is idle. False if the controller refused."""
        c = self.controller
        if c.stopped or c.failed:
            return False
        c.set_task(task)
        return c.running or c.start()

    def stop(self) -> None:
        """Stop the policy and move the arm back to the pose it had at load."""
        self.controller.reset()

    def close(self) -> None:
        """Stop, move the arm back, disconnect, free the GPU."""
        self.controller.stop()
        self._thread.join(timeout=60)
        # If the Pi host is gone, unsent commands would block the LeKiwi client's disconnect forever
        # (ZMQ's default linger): allow 1 s to flush them instead.
        cmd_socket = getattr(self.ctx.hardware.robot_wrapper.inner, "zmq_cmd_socket", None)
        if cmd_socket is not None:
            cmd_socket.setsockopt(zmq.LINGER, 1000)
        try:
            self.strategy.teardown(self.ctx)
        finally:
            self._shutdown.set()
            if self.cfg.display_data:
                shutdown_visualization(self.cfg.display_mode)
            del self.ctx, self.strategy, self.controller
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


class _QueueLogHandler(logging.Handler):
    def __init__(self, sink: queue.Queue):
        super().__init__(logging.INFO)
        self.sink = sink
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname).1s %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.sink.put(("log", self.format(record)))
        except Exception:
            self.handleError(record)


class App(tk.Tk):
    IDLE_BG = "#e8e8e8"
    ACTIVE_BG = "#7bd389"

    def __init__(self, ip: str):
        super().__init__()
        self.title("LeKiwi inference")
        self.session: Session | None = None
        self.busy = False
        self.current_task: str | None = None
        self._closed = False
        self._inbox: queue.Queue = queue.Queue()
        self._models = {w.label: w for w in model_choices(Path(constants.HF_HUB_CACHE))}
        settings = self._read_settings()

        logging.getLogger().addHandler(_QueueLogHandler(self._inbox))
        self._build(ip or settings.get("ip", DEFAULT_IP), settings)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.bind("<Escape>", lambda _e: self.stop())
        for i in range(len(TASKS)):
            self.bind(f"<Key-{i + 1}>", lambda _e, t=TASKS[i]: self._task_key(t))
        self._set_state("Not loaded. Pick weights and press Load.")
        self._refresh_checkpoints(select=settings.get("checkpoint"))
        self.after(100, self._poll)

    # ---- layout ----

    def _build(self, ip: str, settings: dict) -> None:
        pad = {"padx": 6, "pady": 3}
        self.big_font = tkfont.nametofont("TkDefaultFont").copy()
        self.big_font.configure(size=12)
        self.bold_font = self.big_font.copy()
        self.bold_font.configure(weight="bold")
        w = ttk.LabelFrame(self, text="Weights")
        w.pack(fill="x", **pad)
        ttk.Label(w, text="Model").grid(row=0, column=0, sticky="w", **pad)
        self.model_var = tk.StringVar(value=settings.get("model", next(iter(self._models), "")))
        self.model_box = ttk.Combobox(w, textvariable=self.model_var, values=list(self._models), width=62)
        self.model_box.grid(row=0, column=1, columnspan=3, sticky="we", **pad)
        self.model_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_checkpoints())
        self.model_box.bind("<Return>", lambda _e: self._refresh_checkpoints())
        ttk.Button(w, text="Browse...", command=self._browse).grid(row=0, column=4, **pad)

        ttk.Label(w, text="Checkpoint").grid(row=1, column=0, sticky="w", **pad)
        self.ckpt_var = tk.StringVar()
        self.ckpt_box = ttk.Combobox(w, textvariable=self.ckpt_var, width=40)
        self.ckpt_box.grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(w, text="Robot IP").grid(row=2, column=0, sticky="w", **pad)
        self.ip_var = tk.StringVar(value=ip)
        ttk.Entry(w, textvariable=self.ip_var, width=16).grid(row=2, column=1, sticky="w", **pad)
        self.rtc_var = tk.BooleanVar(value=settings.get("rtc", True))
        ttk.Checkbutton(w, text="RTC (smooth chunks)", variable=self.rtc_var).grid(
            row=2, column=2, sticky="w"
        )
        self.display_var = tk.BooleanVar(value=True)  # Rerun opens with every Load; untick to save bandwidth
        ttk.Checkbutton(w, text="Rerun viewer", variable=self.display_var).grid(row=2, column=3, sticky="w")

        self.load_btn = ttk.Button(w, text="Load", command=self.load)
        self.load_btn.grid(row=3, column=0, **pad)
        self.unload_btn = ttk.Button(w, text="Unload", command=self.unload)
        self.unload_btn.grid(row=3, column=1, sticky="w", **pad)
        w.columnconfigure(3, weight=1)

        t = ttk.LabelFrame(self, text="Task  (keys 1-6)")
        t.pack(fill="x", **pad)
        self.task_btns: dict[str, tk.Button] = {}
        for i, task in enumerate(TASKS):
            b = tk.Button(
                t,
                text=f"{i + 1}. {task}",
                width=34,
                height=2,
                font=self.big_font,
                bg=self.IDLE_BG,
                command=lambda x=task: self.run_task(x),
            )
            b.grid(row=i // 2, column=i % 2, sticky="we", padx=4, pady=4)
            self.task_btns[task] = b
        self.custom_var = tk.StringVar()
        custom = ttk.Entry(t, textvariable=self.custom_var, width=48)
        custom.grid(row=3, column=0, sticky="we", padx=4, pady=4)
        custom.bind("<Return>", lambda _e: self._run_custom())
        self.custom_btn = ttk.Button(t, text="Run this text", command=self._run_custom)
        self.custom_btn.grid(row=3, column=1, sticky="w", padx=4, pady=4)

        c = ttk.Frame(self)
        c.pack(fill="x", **pad)
        self.stop_btn = tk.Button(
            c,
            text="STOP  (Esc)\narm returns to its pose at Load",
            bg="#e05555",
            fg="white",
            activebackground="#c03030",
            font=self.bold_font,
            command=self.stop,
        )
        self.stop_btn.pack(side="left", padx=4)
        self.state_var = tk.StringVar()
        ttk.Label(c, textvariable=self.state_var, font=self.big_font, wraplength=520).pack(
            side="left", padx=10
        )

        self.log_box = scrolledtext.ScrolledText(
            self, height=12, width=100, state="disabled", font="TkFixedFont"
        )
        self.log_box.pack(fill="both", expand=True, **pad)
        self._update_buttons()

    # ---- helpers ----

    def _call_soon(self, fn: Callable[[], None]) -> None:
        """Run fn on the Tk thread (worker threads must not touch widgets)."""
        self._inbox.put(("call", fn))

    def destroy(self) -> None:
        self._closed = True
        super().destroy()

    def _poll(self) -> None:
        lines = []
        while not self._closed:
            try:
                kind, item = self._inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                lines.append(item)
            else:
                item()
        if self._closed:
            return
        if lines:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", "\n".join(lines) + "\n")
            extra = int(self.log_box.index("end-1c").split(".")[0]) - LOG_LINES
            if extra > 0:
                self.log_box.delete("1.0", f"{extra + 1}.0")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(100, self._poll)

    def _set_state(self, text: str) -> None:
        self.state_var.set(text)

    def _update_buttons(self) -> None:
        loaded = self.session is not None
        self.load_btn.configure(state="disabled" if loaded or self.busy else "normal")
        self.unload_btn.configure(state="normal" if loaded and not self.busy else "disabled")
        run_state = "normal" if loaded and not self.busy else "disabled"
        for task, b in self.task_btns.items():
            b.configure(state=run_state, bg=self.ACTIVE_BG if task == self.current_task else self.IDLE_BG)
        self.custom_btn.configure(state=run_state)
        self.stop_btn.configure(state=run_state)

    def _source(self) -> str:
        text = self.model_var.get().strip()
        return self._models[text].source if text in self._models else text

    def _browse(self) -> None:
        folder = filedialog.askdirectory(title="Model or checkpoint folder", initialdir=str(Path.cwd()))
        if folder:
            self.model_var.set(folder)
            self._refresh_checkpoints()

    def _refresh_checkpoints(self, select: str | None = None) -> None:
        source = self._source()
        if not source:
            return
        folder = Path(source).expanduser()
        if folder.is_dir():
            self._show_checkpoints(local_checkpoints(folder), select)
            return
        self._show_checkpoints(["main"], select)

        def fetch() -> None:
            try:
                revs = hub_revisions(source)
            except Exception as e:
                log.warning("Could not list the branches of %s: %s", source, e)
                return
            self._call_soon(lambda: self._source() == source and self._show_checkpoints(revs, select))

        threading.Thread(target=fetch, daemon=True).start()

    def _show_checkpoints(self, names: list[str], select: str | None) -> None:
        self.ckpt_box.configure(values=names)
        if select in names:
            self.ckpt_var.set(select)
        elif self.ckpt_var.get() not in names:
            # Hub: main is the final model; local: the newest checkpoint
            self.ckpt_var.set("main" if names[:1] == ["main"] else (names[-1] if names else ""))

    def _read_settings(self) -> dict:
        try:
            return json.loads(SETTINGS_FILE.read_text())
        except (OSError, ValueError):
            return {}

    def _save_settings(self) -> None:
        data = {
            "model": self.model_var.get(),
            "checkpoint": self.ckpt_var.get(),
            "ip": self.ip_var.get(),
            "rtc": self.rtc_var.get(),
        }
        try:
            SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS_FILE.write_text(json.dumps(data, indent=1))
        except OSError as e:
            log.warning("Could not save settings: %s", e)

    # ---- actions ----

    def load(self) -> None:
        if self.session is not None or self.busy:
            return
        source, ckpt, ip = self._source(), self.ckpt_var.get().strip(), self.ip_var.get().strip()
        rtc, display = self.rtc_var.get(), self.display_var.get()
        if not source:
            self._set_state("Pick a model first.")
            return
        self.busy = True
        self._update_buttons()
        self._set_state(f"Loading {source} [{ckpt or 'main'}] and connecting to {ip} ...")

        def work() -> None:
            try:
                policy_path, revision = resolve_weights(source, ckpt)
                policy_cfg = read_policy_config(policy_path, revision)
                args = build_args(policy_path, revision, policy_cfg, TASKS[0], ip, rtc, display)
                log.info("Same as: lerobot-rollout %s", " ".join(shlex.quote(a) for a in args))
                cfg = parse_config(args)
                session = Session(
                    cfg, on_event=lambda ev, payload: self._call_soon(lambda: self._on_event(ev))
                )
            except BaseException:
                tb = traceback.format_exc()
                log.error("Load failed:\n%s", tb)
                self._call_soon(lambda: self._load_done(None, tb.strip().splitlines()[-1]))
                return
            name = f"{policy_cfg.get('type', '?')} from {policy_path}" + (
                f" @ {revision}" if revision else ""
            )
            self._call_soon(lambda: self._load_done(session, name))

        threading.Thread(target=work, name="load", daemon=True).start()

    def _load_done(self, session: Session | None, message: str) -> None:
        self.busy = False
        self.session = session
        self.current_task = None
        if session is None:
            self._set_state(f"Load failed: {message}")
        else:
            self._save_settings()
            self._set_state(f"Ready: {message}. Robot idle; click a task to start.")
        self._update_buttons()

    def run_task(self, task: str) -> None:
        task = task.strip()
        if self.session is None or self.busy or not task:
            return
        if not self.session.run(task):
            self._set_state("The rollout refused to start (see the log). Unload and load again.")
            return
        self.current_task = task if task in self.task_btns else None
        self._set_state(f"Running: {task!r}")
        self._update_buttons()

    def _run_custom(self) -> None:
        self.run_task(self.custom_var.get())

    def _task_key(self, task: str) -> None:
        if isinstance(self.focus_get(), (tk.Entry, ttk.Entry)):  # typing digits in a field
            return
        self.run_task(task)

    def stop(self) -> None:
        if self.session is None or self.busy:
            return
        if self.session.controller.stopped:
            self._set_state(
                "The rollout already stopped; the robot holds its pose. Press Unload, then Load again."
            )
            return
        self.session.stop()
        self.current_task = None
        self._set_state("Stopping: arm returning to its pose at Load ...")
        self._update_buttons()

    def _on_event(self, ev: RolloutEvent) -> None:
        if self.session is None:
            return
        if ev is RolloutEvent.RESET_DONE:
            self._set_state("Idle: arm back at its pose at Load. Click a task to start.")
        elif ev is RolloutEvent.RESET_SKIPPED:
            self._set_state("Idle: holding the current pose. Click a task to start.")
        elif ev is RolloutEvent.RESET_FAILED:
            self._set_state("Idle, but the return move failed: the arm may be anywhere. Check it.")
        elif ev is RolloutEvent.SEGMENT_ENDED:
            self._set_state("Run ended on its own; the robot is holding. Click a task to start.")
        elif ev in (RolloutEvent.ENGINE_FAILED, RolloutEvent.STRATEGY_FAILED):
            log.error("Rollout failed:\n%s", self.session.controller.failure_traceback)
            self._set_state("FAILED (see the log). Press Unload, then Load again.")
        elif ev is RolloutEvent.STOPPED and not self.busy and not self.session.controller.failed:
            self._set_state("The rollout stopped (see the log). Press Unload, then Load again.")
        if ev not in (RolloutEvent.SEGMENT_STARTED, RolloutEvent.QUERY_ANSWERED):
            self.current_task = None
        self._update_buttons()

    def unload(self, then: Callable[[], None] | None = None) -> None:
        session = self.session
        if session is None or self.busy:
            return
        self.busy = True
        self.current_task = None
        self._update_buttons()
        self._set_state("Unloading: arm returning to its pose at Load, then disconnecting ...")

        def work() -> None:
            try:
                session.close()
            except BaseException:
                log.error("Unload error:\n%s", traceback.format_exc())
            self._call_soon(lambda: self._unload_done(then))

        threading.Thread(target=work, name="unload", daemon=True).start()

    def _unload_done(self, then: Callable[[], None] | None) -> None:
        self.busy = False
        self.session = None
        self._set_state("Not loaded. Pick weights and press Load.")
        self._update_buttons()
        if then is not None:
            then()

    def on_close(self) -> None:
        if self.session is None:
            if not self.busy:
                self.destroy()
            return
        self.unload(then=self.destroy)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Inference GUI for the real LeKiwi (see the header of this file)."
    )
    p.add_argument("--ip", default=None, help=f"Robot host IP (default: last used, else {DEFAULT_IP}).")
    args = p.parse_args()

    register_third_party_plugins()
    init_logging()
    log.info("Robot host command (on the Pi): %s", HOST_COMMAND)
    app = App(args.ip)
    # Ctrl+C in the terminal: close cleanly (the periodic _poll keeps Python running to receive it).
    signal.signal(signal.SIGINT, lambda *_: app.after(0, app.on_close))
    app.mainloop()


if __name__ == "__main__":
    main()
