"""SmolVLA runner for the VLA skills (`script.policy: smolvla`), in-process with lerobot.

Loading and inference follow the teammate's paraflex_sim/eval_smolvla.py: `PreTrainedConfig` +
`get_policy_class(...).from_pretrained` + `make_pre_post_processors(pretrained_path=...)` (the saved
preprocessor already renames front / wrist to camera1 / camera2, the map the model was trained
with), `prepare_observation_for_inference(obs, device, task, "lekiwi_client")`,
`predict_action_chunk`, postprocessor -> (chunk, 9) actions in dataset units.

Chunks are played back by elapsed time at `fps` (the control loop may tick slower than 30 Hz);
a new chunk is inferred when `n_action_steps` actions have been used. Only the arm keys are
returned: the VLA skill forces the base to zero. Whether a run is over is decided by the skill's
stop rule, not here. The state is always the 9 dataset values (6 arm joints + 3 base velocities), as
lerobot-rollout sends them: the Maxwell-HSU lekiwi-final-smolvla-* config.json declares
observation.state [6], but the saved normalizer stats are 9-dim and the normalizer does not slice,
so 6 values would fail (scripts/check_vla_checkpoint.py reports both). No RTC here (lerobot-rollout
uses --inference.type=rtc): expect a short pause and less smooth motion at every new chunk.

UNTESTED on hardware and not run in automated tests (needs lerobot, torch and a GPU). On the real
robot it needs `real.motion.arm_enabled` (each joint target step-limited by the backend).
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
    """`SkillSettings.vla` for policy smolvla. `observe()` returns the newest backend observation
    (state keys + `front` / `wrist` RGB frames)."""

    mock = False

    def __init__(self, cfg: Any, observe: Callable[[], dict[str, Any]]) -> None:
        self.cfg = cfg
        self.observe = observe
        self._loaded: tuple[Any, Any, Any] | None = None
        self._lock = threading.Lock()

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
            log.info("SmolVLA loaded from %s in %.1f s", path, time.monotonic() - t0)

    def make(self, kind: str, instruction: str, params: dict[str, Any]) -> SmolVlaRun:
        self.ensure_loaded()
        assert self._loaded is not None
        policy, pre, post = self._loaded
        policy.reset()
        return SmolVlaRun(policy, pre, post, instruction, self.observe, self.cfg)

    def release(self, station: str) -> dict[str, Any]:
        return {}  # real robot / no ground truth: the skill only opens the gripper


class SmolVlaRun:
    mock = False
    name = "smolvla"

    def __init__(self, policy: Any, pre: Any, post: Any, task: str, observe: Callable[[], dict[str, Any]],
                 cfg: Any) -> None:
        self.policy, self.pre, self.post, self.task, self.observe, self.cfg = policy, pre, post, task, observe, cfg
        self.n_steps = int(cfg.n_action_steps or getattr(policy.config, "n_action_steps", 50))
        self.chunk: Any = None
        self.chunk_t = 0.0

    def _infer(self) -> Any:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        from lerobot.policies.utils import prepare_observation_for_inference  # noqa: PLC0415

        obs = self.observe()
        missing = [k for k in (*STATE_NAMES, "front", "wrist") if k not in obs]
        if missing:
            raise RuntimeError(f"observation lacks {missing} (cameras front + wrist and the 9 state keys)")
        x = {"observation.state": np.asarray([float(obs[k]) for k in STATE_NAMES], dtype=np.float32),
             "observation.images.front": obs["front"], "observation.images.wrist": obs["wrist"]}
        with torch.inference_mode():
            device = torch.device(self.policy.config.device)
            batch = self.pre(prepare_observation_for_inference(x, device, self.task, "lekiwi_client"))
            chunk = self.policy.predict_action_chunk(batch)
            return self.post(chunk).squeeze(0).float().cpu().numpy()

    def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
        i = int((t - self.chunk_t) * self.cfg.fps)
        if self.chunk is None or i >= min(self.n_steps, len(self.chunk)):
            self.chunk, self.chunk_t, i = self._infer(), t, 0
        a = self.chunk[i]
        return {k: float(a[j]) for j, k in enumerate(STATE_NAMES) if k in ARM_KEYS}
