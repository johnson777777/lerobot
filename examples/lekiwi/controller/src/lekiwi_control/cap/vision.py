"""Gemini (through OpenRouter) on a camera image: object boxes, or a free-form answer.

Behind the CaP tools `detect_obs_vlm()` and `ask_vision()`: called only when the model asks, never
automatically (team choice 2026-12-07). Paid per call. Boxes are requested in Gemini's own format
("box_2d": [ymin, xmin, ymax, xmax], 0-1000) and returned normalised as (u0, v0, u1, v1) in 0..1,
the same as detect_obs() boxes, so they go through the same camera geometry.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any

from .llm import LlmClient, LlmError

DETECT_PROMPT = """Find every object of these kinds in the image: {labels}.
Answer ONLY with a JSON list, no other text. One entry per object instance:
{{"label": <one of the kinds above, exactly>, "box_2d": [ymin, xmin, ymax, xmax] (integers 0-1000), "confidence": 0.0-1.0}}
Include partly visible objects. If none are visible, answer []."""

ASK_PROMPT = """You are the eyes of a small mobile robot with an arm. Look at the image from its {camera} camera
and answer briefly and concretely (directions as left / right / ahead in the image).
Question: {question}"""


def image_part(jpeg: bytes) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def parse_boxes(text: str, labels: list[str]) -> list[dict[str, Any]]:
    """Gemini's reply -> [{"label", "conf", "box": [u0, v0, u1, v1]}]; unknown labels and bad entries dropped."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise LlmError(f"no JSON list in the vision reply: {text[:200]!r}")
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise LlmError(f"bad JSON in the vision reply: {exc}") from exc
    lower = {lab.lower(): lab for lab in labels}
    out = []
    for it in items if isinstance(items, list) else []:
        try:
            lab = lower.get(str(it["label"]).strip().lower())
            y0, x0, y1, x1 = (float(v) / 1000.0 for v in it["box_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        if lab is None or not (x1 > x0 and y1 > y0):
            continue
        clip = lambda v: round(min(1.0, max(0.0, v)), 4)  # noqa: E731
        out.append({"label": lab, "conf": round(float(it.get("confidence", 0.5)), 3),
                    "box": [clip(x0), clip(y0), clip(x1), clip(y1)]})
    return out


def vlm_detect(llm: LlmClient, jpeg: bytes, labels: list[str]) -> list[dict[str, Any]]:
    msg = [{"role": "user", "content": [{"type": "text", "text": DETECT_PROMPT.format(labels=", ".join(labels))},
                                        image_part(jpeg)]}]
    return parse_boxes(llm.complete(msg), labels)


def ask_vision(llm: LlmClient, jpeg: bytes, question: str, camera: str = "front") -> str:
    msg = [{"role": "user", "content": [{"type": "text", "text": ASK_PROMPT.format(camera=camera, question=question)},
                                        image_part(jpeg)]}]
    return llm.complete(msg).strip()
