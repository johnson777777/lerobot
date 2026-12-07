"""Front-camera detector plug-in (open-vocabulary model on the real robot).

A detector is any object with

    detect(image) -> list[RawDetection | dict]

where `image` is the RGB uint8 front frame (H, W, 3) and each result has
`label`, `box` (u0, v0, u1, v1 normalized to [0, 1]), optional `score` and
`track_id`. The category / home is assigned afterwards by `CategoryMap`, so the
detector only needs to name what it sees (prompt it with
`CategoryMap.label_vocabulary()`).

Load with `load_detector("module:factory", vocabulary=[...])`. The open-vocabulary
model itself is a teammate's module; nothing here downloads weights.
Simulators publish ground-truth boxes instead (`front_detections` in the
observation), so no detector runs there.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Protocol

from .detections import CategoryMap, Detection


@dataclass(frozen=True)
class RawDetection:
    label: str
    box: tuple[float, float, float, float]
    score: float = 1.0
    track_id: str | None = None


class Detector(Protocol):
    def detect(self, image: Any) -> list[Any]: ...


def load_detector(spec: str, **kwargs: Any) -> Detector:
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"detector must be 'module:factory', got {spec!r}")
    return getattr(importlib.import_module(module_name), attr)(**kwargs)


def annotate(raw: list[Any], categories: CategoryMap, min_score: float = 0.0) -> list[Detection]:
    """Detector output -> Detections with kind/category; unknown labels and low scores dropped."""
    out = []
    for r in raw:
        d = r if isinstance(r, dict) else {"label": r.label, "box": r.box, "score": r.score, "track_id": r.track_id}
        score = float(d.get("score", 1.0))
        if score < min_score:
            continue
        det = categories.annotate(str(d["label"]), tuple(float(v) for v in d["box"]), score,  # type: ignore[arg-type]
                                  d.get("track_id"))
        if det is not None:
            out.append(det)
    return out
