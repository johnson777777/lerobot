"""The grab and the place of nav_pipeline.py --pick-place --vla: a LeRobot policy trained on the real set jjjff/lekiwi-all
(default Maxwell-HSU/lekiwi-final-smolvla-real, checkpoint 40k) drives the arm from the robot's front and wrist images,
its 9-D state and the task string of the set, as on the real robot; isaac_server.py's judge (the package's
final_tasks.Judge) says when the object is held at rest (grab) or lies in the container (place).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from paraflex_env import GRIPPER_KEY

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

ARM_KEYS = [
    f"arm_{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
]
# the task strings of jjjff/lekiwi-all per category: (grab, place)
TASKS = {
    "screw": ("Grab the screw", "Place the screw in the green box"),
    "tool": ("Pick up the tool", "Place the tool in the blue box"),
    "marker": ("Grasp the marker", "Place the marker in the white bin"),
}


class VLASkill:
    def __init__(self, path: str, revision: str | None = None, base: bool = False):
        if not Path(path).exists():
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            repo, _, sub = path.partition("@")
            local = snapshot_download(repo, revision=revision, allow_patterns=[f"{sub}/*"] if sub else None)
            path = str(Path(local) / sub) if sub else local
        cfg = PreTrainedConfig.from_pretrained(path)
        self.policy = get_policy_class(cfg.type).from_pretrained(path).to("cuda").eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
        )
        self.base = base  # pass the policy's base velocities on (else the base stays still)
        self.path = path
        logging.info("VLA %s (%s), n_action_steps %s", path, cfg.type, self.policy.config.n_action_steps)

    @torch.inference_mode()
    def act(self, state: np.ndarray, front: np.ndarray, wrist: np.ndarray, task: str) -> np.ndarray:
        obs = {
            "observation.state": np.asarray(state, dtype=np.float32),
            "observation.images.front": front,
            "observation.images.wrist": wrist,
        }
        batch = self.pre(prepare_observation_for_inference(obs, torch.device("cuda"), task, "lekiwi_client"))
        return self.post(self.policy.select_action(batch)).squeeze(0).float().cpu().numpy()

    def run(
        self,
        sim,
        io,
        overview,
        kind: str,
        oid: str,
        container: str,
        category: str,
        done_of,
        max_s: float,
        fps: int,
    ) -> dict:
        """The policy on the task string of `kind` until done_of(status, step) or max_s; one 30 Hz step per action."""
        task = TASKS[category][0 if kind == "grab" else 1]
        sim.judge_begin(kind, oid, container)
        self.policy.reset()
        st, actions = {}, []
        for i in range(round(max_s * fps)):
            a = self.act(sim.state_vector(), sim.render("front"), sim.render("wrist"), task)
            actions.append(a.tolist())
            cmd = {**dict(zip(ARM_KEYS, a[:5].tolist(), strict=True)), GRIPPER_KEY: float(a[5])}
            cmd.update(
                {"x.vel": float(a[6]), "y.vel": float(a[7]), "theta.vel": float(a[8])}
                if self.base
                else {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
            )
            sim.step(cmd, render=False)
            io.steps += 1
            if overview is not None:
                overview(f"{'4:VLA GRAB' if kind == 'grab' else '6:VLA PLACE'} {i / fps:4.1f}s")
            st = sim.judge_status()
            if done_of(st, i):
                break
        sim.judge_end()
        return {
            **st,
            "contacts": sorted(sim.robot_contacts()),  # during the policy's steps (io does not see them)
            "task": task,
            "t": round((i + 1) / fps, 2),
            "phase": "done",
            "log": [f"vla:{task}"],
            "grip_pct": float(actions[-1][5]) if actions else None,
            "base_cmd_max": float(np.abs(np.array(actions)[:, 6:9]).max()) if actions else 0.0,
        }
