"""Claude as the judge at the mission's still decision points (run_servo.py --judge haiku|sonnet); OWL keeps the
realtime driving. Reuses examples/lekiwi/auto_pilot.py as is: its system prompt, reference images, structured output,
advisor and spend cap (AutoPilot.ask)."""

from __future__ import annotations

import base64
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

LEKIWI = Path(__file__).resolve().parents[4]  # examples/lekiwi (auto_pilot.py, auto_ref/)


class AfterGrab(BaseModel):
    holding: Literal["screw", "tool", "marker", "none"]
    target: Literal["wrist", "front", "none"]  # where the target lies on the floor now when not held
    reason: str


def _jpeg(img: np.ndarray) -> dict[str, Any]:
    import cv2  # noqa: PLC0415

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(buf.tobytes()).decode()}}


class ClaudeJudge:
    def __init__(self, model: str, max_usd: float, log: Callable[[str], None]) -> None:
        if str(LEKIWI) not in sys.path:
            sys.path.insert(0, str(LEKIWI))
        import auto_pilot as ap  # noqa: PLC0415

        self.ap = ap
        self.pilot = ap.AutoPilot(send=None, log=log, port=0)
        self.pilot.model = ap.MODELS.get(model, model)
        self.pilot.max_credit = max_usd

    @property
    def spent(self) -> float:
        return self.pilot.spent

    def after_grab(self, images: dict[str, np.ndarray], cat: str) -> AfterGrab:
        """Blocking (run it in a thread). images: RGB front / wrist taken after the VLA grab, arm at its end pose."""
        name = cat.rstrip("s")  # markers -> marker (auto_pilot's class names)
        ap = self.ap
        frames = [{"type": "text", "text": "FRONT camera now:"}, _jpeg(images["front"]),
                  {"type": "text", "text": "WRIST camera now:"}, _jpeg(images["wrist"])]
        q = (ap.HELD_Q + f" Then: the robot just tried to grab a {name}. If nothing is held, where does a {name} lie "
             f"on the floor now: 'wrist' if one is in the WRIST image, else 'front' if one is in the FRONT image, else "
             "'none'. Objects inside a bin do not count. target = 'none' when something is held.")
        return self.pilot.ask(ap.CATALOG() + ap.HELD_REFS() + frames + [{"type": "text", "text": q}], AfterGrab)
