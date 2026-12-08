"""The servo's detector: OWLv2 (default) or the YOLO model, chosen by `detector` in configs/servo.yaml.

OWLv2 is prompted with `owl.prompts` and its labels are renamed to the YOLO class names the rest of the servo uses
(`red_marker`, `white_bin`, ...), each prompt with its own minimum score. Real runs 2026-12-09: the YOLO model called
tripod feet, a fan, people and the gripper `red_marker` at up to 0.94; OWLv2 ignored them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import OwlConfig, ServoConfig


class OwlServoDetector:
    def __init__(self, cfg: OwlConfig, frames_bgr: bool) -> None:
        from ..perception.owl_detector import OwlDetector  # noqa: PLC0415

        self.cfg, self.bgr = cfg, frames_bgr
        self.wrist = {**cfg.prompts, **cfg.wrist_prompts}
        self.owl = OwlDetector(list(cfg.prompts), model=cfg.model, device=cfg.device,
                               min_score=min(s for _, s in self.wrist.values()))

    def detect_many(self, images: list[np.ndarray]) -> list[list[dict[str, Any]]]:
        """images: [front, wrist] (every caller); the wrist also gets cfg.wrist_prompts."""
        out = []
        for k, img in enumerate(images):
            p = self.wrist if k == 1 else self.cfg.prompts
            rgb = np.ascontiguousarray(np.asarray(img)[..., ::-1]) if self.bgr else np.asarray(img)
            out.append([{**d, "label": p[d["label"]][0]} for d in self.owl.detect(rgb, list(p))
                        if d["score"] >= p[d["label"]][1]])
        return out


def make_detector(cfg: ServoConfig) -> Any:
    if cfg.detector == "owl":
        return OwlServoDetector(cfg.owl, cfg.yolo.frames_bgr)
    from .yolo import YoloDetector  # noqa: PLC0415

    return YoloDetector(cfg.yolo)
