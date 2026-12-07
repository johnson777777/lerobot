"""Front-camera perception for the circle-layout plan: image-space detections,
category map, detector plug-in, image embedders (DECISIONS 2026-12-06)."""

from .detections import CategoryMap, Detection, FrameObs, HomeSpec, pixel_bearing

__all__ = ["CategoryMap", "Detection", "FrameObs", "HomeSpec", "pixel_bearing"]
