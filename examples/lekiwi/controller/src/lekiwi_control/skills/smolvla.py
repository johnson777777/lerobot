"""SmolVLA runner for the VLA skills (`script.policy: smolvla`), in-process with lerobot.

Loading and inference follow the teammate's paraflex_sim/eval_smolvla.py: `PreTrainedConfig` +
`get_policy_class(...).from_pretrained` + `make_pre_post_processors(pretrained_path=...)` (the saved
preprocessor already renames front / wrist to camera1 / camera2, the map the model was trained
with), `prepare_observation_for_inference(obs, device, task, "lekiwi_client")`,
`predict_action_chunk`, postprocessor -> (chunk, 9) actions in dataset units.

Actions come from lerobot's own RTC engine (`lerobot.inference`, what `lerobot-rollout --inference.type=rtc`
runs): chunks computed in a background thread, guided RTC, one queued action per control tick, sent as they are
(NativeRtcRun). Only its native settings are tunable: rtc execution_horizon / max_guidance_weight, queue_threshold,
fps (one action per tick: the control loop runs at fps) and the policy's denoising steps. Only the arm keys are
returned: the VLA skill forces the base to zero. Whether a run is over is decided by the skill's stop rule. The
state is always the 9 dataset values (6 arm joints + 3 base velocities), as lerobot-rollout sends them.

Not run in automated tests (needs lerobot, torch and a GPU). On the real robot it needs `real.motion.arm_enabled`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger("lekiwi_control.smolvla")

STATE_NAMES = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos", "arm_wrist_flex.pos",
               "arm_wrist_roll.pos", "arm_gripper.pos", "x.vel", "y.vel", "theta.vel")  # dataset order
ARM_KEYS = STATE_NAMES[:6]


def resolve_checkpoint(cfg: Any) -> str:
    """Local checkpoint dir for `cfg.path` (+ `cfg.subfolder`): a local dir as is, else the Hub repo
    (only the subfolder is downloaded; the Maxwell-HSU repos keep 16 checkpoints and nothing at the root)."""
    sub = getattr(cfg, "subfolder", None)
    local = Path(cfg.path).expanduser()
    if local.exists():
        return str(local / sub if sub and (local / sub).is_dir() else local)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    root = snapshot_download(cfg.path, revision=cfg.revision, allow_patterns=[f"{sub}/*"] if sub else None)
    return str(Path(root) / sub) if sub else root


class SmolVlaProvider:
    """`SkillSettings.vla` for policy smolvla (any lerobot chunk policy: SmolVLA, pi0.5, ...). `observe()`
    returns the newest backend observation (state keys + `front` / `wrist` RGB frames)."""

    mock = False

    def __init__(self, cfg: Any, observe: Callable[[], dict[str, Any]]) -> None:
        self.cfg = cfg
        self.observe = observe
        self._loaded: tuple[Any, Any, Any] | None = None
        self._lock = threading.Lock()
        self.current: NativeRtcRun | None = None

    def ensure_loaded(self) -> None:
        """Blocking (seconds to minutes): call from a worker thread."""
        with self._lock:
            if self._loaded is not None:
                return
            from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: PLC0415

            path = resolve_checkpoint(self.cfg)
            t0 = time.monotonic()
            config = PreTrainedConfig.from_pretrained(path)
            policy = get_policy_class(config.type).from_pretrained(path)
            policy.eval()
            pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(path))
            self._loaded = (policy, pre, post)
            log.info("VLA %s loaded from %s in %.1f s", config.type, path, time.monotonic() - t0)

    def make(self, kind: str, instruction: str, params: dict[str, Any]) -> NativeRtcRun:
        self.ensure_loaded()
        assert self._loaded is not None
        cur = self.current
        if cur is not None and cur.reusable(self.cfg):
            cur.restart(instruction)  # same engine: policy, processors and action queue reset, new task
            return cur
        if cur is not None:
            cur.shutdown()  # one engine at a time
        policy, pre, post = self._loaded
        self.current = NativeRtcRun(policy, pre, post, instruction, self.observe, self.cfg)
        return self.current  # the tuning panel reads its latency / starvation

    def prepare(self) -> None:
        """Build the RTC engine ahead of the first run (blocking ~2.5 s: call from a worker thread). The engine takes
        its camera shapes from this observation: without both frames, leave it to the first run."""
        obs = self.observe()
        if not all(obs.get(c) is not None for c in ("front", "wrist")):
            log.warning("VLA warm-up skipped: no front/wrist frame yet")
            return
        self.make("pick", "warm up", {}).close()

    def shutdown(self) -> None:
        if self.current is not None:
            self.current.shutdown()
            self.current = None

    def release(self, station: str) -> dict[str, Any]:
        return {}  # real robot / no ground truth: the skill only opens the gripper


class _EngineRobot:
    """What the RTC engine needs to know about the robot (lerobot.inference.base.InferenceRobot). It never sends:
    VlaSkill does. No hold support, as LeKiwiClient under lerobot-rollout."""

    action_features = dict.fromkeys(STATE_NAMES, float)
    robot_type = "lekiwi_client"
    observation_time = None  # the engine takes the time of notify_observation
    supports_hold = supports_command_hold = supports_position_hold = False

    def configure_hold(self) -> None:
        return None


class NativeRtcRun:
    """VLA runs on lerobot's RTC engine, as lerobot-rollout --inference.type=rtc: every step() publishes the
    newest observation and dispatches the next queued action unchanged (none while the queue is empty).

    Building the engine takes ~2.5 s on the Thor (blocking the event loop), so one engine serves every run:
    close() only pauses it, and restart() clears the episode state (policy + processors + action queue, the
    in-flight chunk is discarded) and sets the new task. A changed RTC setting (tuning panel) or a failed engine
    makes the provider build a new one."""

    mock = False
    name = "lerobot-rtc"

    def __init__(self, policy: Any, pre: Any, post: Any, task: str, observe: Callable[[], dict[str, Any]],
                 cfg: Any) -> None:
        import numpy as np  # noqa: PLC0415

        from lerobot.inference import RTCInferenceConfig, create_inference_engine  # noqa: PLC0415
        from lerobot.policies import RTCConfig  # noqa: PLC0415
        from lerobot.utils.action_interpolator import ActionInterpolator  # noqa: PLC0415
        from lerobot.utils.feature_utils import combine_feature_dicts, hw_to_dataset_features  # noqa: PLC0415

        self.observe = observe
        obs = observe()
        cams = {c: tuple(np.asarray(obs[c]).shape) for c in ("front", "wrist") if c in obs}
        features = combine_feature_dicts(
            hw_to_dataset_features(dict.fromkeys(STATE_NAMES, float), "action"),
            hw_to_dataset_features({**dict.fromkeys(STATE_NAMES, float), **cams}, "observation"))
        rtc = RTCConfig(execution_horizon=cfg.rtc_horizon, max_guidance_weight=cfg.max_guidance_weight)
        policy.config.rtc_config = rtc  # as rollout/context.py does for --inference.type=rtc
        policy.init_rtc_processor()
        self.engine = create_inference_engine(
            RTCInferenceConfig(rtc=rtc, queue_threshold=cfg.queue_threshold), policy=policy, preprocessor=pre,
            postprocessor=post, robot_wrapper=_EngineRobot(), dataset_features=features,
            ordered_action_keys=list(STATE_NAMES), task=task, fps=cfg.fps, device=policy.config.device)
        self.engine.latency.configure(3600.0)
        self.interp = ActionInterpolator(multiplier=1)
        self.settings = self._settings(cfg)
        self.task = task
        self.engine.reset()
        self.engine.start()
        self.engine.resume()
        self.starved = 0  # ticks with no action to send (the queue ran empty; also while the first chunk computes)

    @staticmethod
    def _settings(cfg: Any) -> tuple[Any, ...]:
        return (cfg.rtc_horizon, cfg.max_guidance_weight, cfg.queue_threshold, cfg.fps)

    def reusable(self, cfg: Any) -> bool:
        return not self.engine.failed and self.settings == self._settings(cfg)

    def restart(self, task: str) -> None:
        """New run on the same engine: nothing from the last run is kept (actions, chunk, policy state)."""
        self.engine.pause()  # already paused by close(); idempotent
        self.engine.reset()
        self.engine.set_task(task)
        self.task = task
        self.interp.reset()
        self.starved = 0
        self.engine.resume()

    @property
    def latencies(self) -> list[float]:
        return self.engine.latency.recent(time.monotonic())

    def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
        from lerobot.inference import dispatch_tick  # noqa: PLC0415

        from .base import SkillError  # noqa: PLC0415

        if self.engine.failed:
            raise SkillError(f"RTC engine failed: {self.engine.failure_traceback}")
        self.engine.notify_observation(dict(self.observe()))
        sent: list[Any] = []
        dispatch_tick(self.engine, self.interp, None, send=sent.append)
        if not sent:
            self.starved += 1
            return {}  # nothing queued: the backend keeps the last commanded joints
        a = sent[0]
        return {k: float(a[i]) for i, k in enumerate(STATE_NAMES) if k in ARM_KEYS}

    def close(self) -> None:
        """End of a run: stop producing actions, keep the engine (and its thread) for the next run."""
        self.engine.pause()
        self.engine.reset()

    def shutdown(self) -> None:
        self.engine.stop()
