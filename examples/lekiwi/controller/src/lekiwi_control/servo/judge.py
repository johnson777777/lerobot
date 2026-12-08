"""Claude as the judge at the mission's still decision points (run_servo.py --judge haiku|sonnet): after a grab
(held?), after a place (in the box?) and before ending on an empty field (anything OWL missed?); OWL keeps the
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


class AfterPlace(BaseModel):
    result: Literal["in_box", "outside", "held", "unsure"]
    u: float  # outside: where it lies in the FRONT image (0-1 from the left), else -1
    v: float  # (0-1 from the top), else -1
    reason: str


class FieldLeft(BaseModel):
    view: int  # the view that shows an object on the floor outside every box, -1 if none
    u: float   # its position in that view (0-1 from the left), else -1
    v: float   # (0-1 from the top), else -1
    object: Literal["screw", "tool", "marker", "none"]
    reason: str


BOX_NAMES = {"white_bin": "white mesh bin", "green_box": "green box", "blue_box": "blue box"}
POS = "u, v = its position in that image as fractions (0 = left / top edge, 1 = right / bottom edge)"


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
        # no gripper reading: closed on nothing it reads the same as on an item (real run 2026-12-09 062835)
        held_q = ap.HELD_Q.replace(" If you are not sure, answer 'none'.", "")
        if name == "screw":  # real run 2026-12-09: two held screws read as 'none'
            held_q += (" A screw can also be held END-ON, pointing at the WRIST camera: the WRIST image then shows "
                       "only a small dark dot or short stub between the fingertips, and the FRONT image shows its "
                       "round head between the fingertips. Or ALONG the fingers: its rod lies on the gripper's centre "
                       "line, its head at the left end. Both count as held.")
        q = (held_q + f" Then: the robot just tried to grab a {name}. If nothing is held, where does a {name} lie "
             f"on the floor now: 'wrist' if one is in the WRIST image, else 'front' if one is in the FRONT image, else "
             "'none'. Objects inside a bin do not count. target = 'none' when something is held.")
        return self.pilot.ask(ap.CATALOG() + ap.HELD_REFS() + frames + [{"type": "text", "text": q}], AfterGrab)

    def after_place(self, images: dict[str, np.ndarray], cat: str, box: str) -> AfterPlace:
        """Blocking. images: RGB front / wrist after the VLA place, backed off, arm at the start pose."""
        name, where = cat.rstrip("s"), BOX_NAMES.get(box, box)
        ap = self.ap
        refs = [{"type": "text", "text": f"Reference: a {name} placed in the {where} at the end of a demo, FRONT then "
                                         "WRIST camera:"}, *ap.ref(f"{name}_place", "end_front", "end_wrist")]
        frames = [{"type": "text", "text": "FRONT camera now:"}, _jpeg(images["front"]),
                  {"type": "text", "text": "WRIST camera now:"}, _jpeg(images["wrist"])]
        q = (f"The robot just tried to put a {name} into the {where}, then backed off. Where is the {name} now? "
             f"'in_box' if it is inside the {where}; 'outside' if it lies on the floor outside the {where}: then {POS} "
             f"in the FRONT image; 'held' if the gripper still holds it; 'unsure' if you cannot tell. "
             "u = v = -1 unless outside.")
        return self.pilot.ask(ap.CATALOG() + refs + frames + [{"type": "text", "text": q}], AfterPlace)

    def field_left(self, views: list[np.ndarray]) -> FieldLeft:
        """Blocking. views: RGB front images of one full turn in place (the last sweep)."""
        ap = self.ap
        frames = [b for k, img in enumerate(views) for b in ({"type": "text", "text": f"View {k}:"}, _jpeg(img))]
        q = ("These are the robot's FRONT camera views from one full turn in place inside the arena. Is any screw, "
             "tool or marker lying on the floor OUTSIDE every bin and box (white mesh bin, green box, blue box)? "
             "Ignore objects inside a bin or box, the robot's own white gripper and its bolts, the arena's stands and "
             "their bolts, and anything beyond the arena walls. Screws are small: look closely. If there is one: "
             f"view = the number of the view where it is closest, {POS}, object = its kind. If none: view = -1, "
             "u = v = -1, object = 'none'.")
        return self.pilot.ask(ap.CATALOG() + frames + [{"type": "text", "text": q}], FieldLeft)
