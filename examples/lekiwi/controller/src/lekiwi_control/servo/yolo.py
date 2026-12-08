"""YOLOv8 detector of the competition objects (SHINE676767/lekiwi-yolo: 9 classes, imgsz 960).

`detect(rgb, classes=None)` -> [{label, score, box: (u0, v0, u1, v1) normalized}], the format of the other detectors
(navigation/align.py). Ultralytics takes numpy images as BGR: RGB frames are flipped first (YoloConfig.frames_bgr).
Needs `pip install ultralytics` (AGPL-3.0; approved by the user 2026-12-08).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import YoloConfig


def _weights(cfg: YoloConfig) -> str:
    local = Path(cfg.repo).expanduser()
    if local.is_dir():
        return str(local / cfg.file)
    if local.suffix == ".pt" and local.exists():
        return str(local)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    return hf_hub_download(cfg.repo, cfg.file)


class YoloDetector:
    def __init__(self, cfg: YoloConfig) -> None:
        from ultralytics import YOLO  # noqa: PLC0415

        self.cfg = cfg
        self.model = YOLO(_weights(cfg), task="detect")
        self.names: dict[int, str] = dict(self.model.names)

    def _bgr(self, img: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(img if self.cfg.frames_bgr else np.asarray(img)[..., ::-1])

    def detect_many(self, images: list[np.ndarray]) -> list[list[dict[str, Any]]]:
        if not images:
            return []
        res = self.model.predict([self._bgr(i) for i in images], imgsz=self.cfg.imgsz, conf=self.cfg.conf,
                                 device=self.cfg.device, verbose=False)
        out = []
        for img, r in zip(images, res, strict=True):
            h, w = img.shape[:2]
            dets = []
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), strict=True):
                dets.append({"label": self.names[int(c)], "score": float(s),
                             "box": (b[0] / w, b[1] / h, b[2] / w, b[3] / h)})
            out.append(dets)
        return out

    def detect(self, image: np.ndarray, classes: list[str] | None = None) -> list[dict[str, Any]]:
        dets = self.detect_many([image])[0]
        return [d for d in dets if classes is None or d["label"] in classes]


def make_yolo_detector(vocabulary: Any = None, **kw: Any) -> YoloDetector:
    """Factory in the `module:factory` form of the other detectors (vocabulary unused: fixed classes)."""
    return YoloDetector(YoloConfig(**kw))
