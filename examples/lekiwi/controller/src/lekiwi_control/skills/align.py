"""`align_view(target)`: view alignment before a VLA call (navigation/align.py), implementation `classical`.

target: "pick/<category>" (wrist camera, arm at home) or "place/<category>" (front camera, arm at carry). Settings:
`script.align` (core/align_config.py). The detector (`script.align.detector`, default OWLv2) is loaded on first use
and kept. A missing detection is not a failure: the skill succeeds with status `not_found` and the robot stays put.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

from ..core.registry import SkillSpec
from ..geometry2d import Pose2, to_frame
from ..navigation.align import align_view
from ..navigation.motion import NavError
from ..perception.detector import load_detector
from . import SkillSettings
from .base import SkillContext, SkillError

_DETECTORS: dict[str, Any] = {}


def _detector(spec: str, vocabulary: list[str], args: dict[str, Any]) -> Any:
    """Blocking on first use (model load, maybe a download): call it in a worker thread (preload / run)."""
    key = f"{spec}|{sorted(args.items())}"
    if key not in _DETECTORS:
        _DETECTORS[key] = load_detector(spec, vocabulary=vocabulary, **args)
    det = _DETECTORS[key]
    takes_prompts = len(inspect.signature(det.detect).parameters) >= 2
    return (lambda img, prompts: det.detect(img, prompts)) if takes_prompts else (lambda img, prompts: det.detect(img))


class _Truth:
    """Ground truth in the paraflex sim (logs only): the seat's object in the base frame (forward, left), or None."""

    def __init__(self, port: Any, seat: str | None) -> None:
        b = getattr(port, "_b", None)
        objects = getattr(getattr(b, "cfg", None), "objects", None) or {}
        self.b, self.oid = b, objects.get(seat) if seat else None

    def __call__(self) -> list[float] | None:
        if self.oid is None or not hasattr(self.b, "robot_pose") or not hasattr(self.b, "object_xyz"):
            return None
        x, y, h = self.b.robot_pose()
        p = self.b.object_xyz(self.oid)
        fwd, left = to_frame(Pose2(x, y, h), (float(p[0]), float(p[1])))
        return [round(fwd, 4), round(left, 4)]


class AlignSkill:
    operator_driven = False

    def __init__(self, settings: SkillSettings) -> None:
        self.s = settings

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        port, script, cats = ctx.robot, self.s.script, self.s.categories
        if port is None or not hasattr(port, "latest") or not hasattr(port, "state"):
            raise SkillError("align_view needs a live robot port (paraflex, or real armed)")
        if script is None:
            raise SkillError("no script config")
        cfg = script.align
        key = str(parameters["target"])
        if key not in cfg.targets:
            raise SkillError(f"no alignment target {key!r} (script.align.targets)")
        action, _, category = key.partition("/")
        if cats is None:
            prompts: list[str] = []
        elif action == "pick":
            prompts = list(cats.categories.get(category, []))
        else:
            prompts = [lbl for h in cats.homes.values() if h.category == category for lbl in h.labels]
        vocab = cats.label_vocabulary() if cats is not None else prompts
        ctx.report_progress(0.1, f"align_view {key}: looking")
        truth = _Truth(port, parameters.get("seat"))
        try:
            detect = await asyncio.to_thread(_detector, cfg.detector, vocab, cfg.detector_args)
            before = truth()
            real = type(getattr(port, "_b", None)).__name__.startswith("Real")  # the LeKiwi client: BGR frames
            out = await align_view(port, detect, key, prompts, cfg, port.cfg, frames_bgr=real and cfg.real_frames_bgr)
            if before is not None:  # simulator only: where the object really is (base frame), before / after
                out["truth_m"] = {"before": before, "after": truth()}
        except NavError as exc:
            raise SkillError(str(exc)) from exc
        except PermissionError as exc:
            raise SkillError(f"command rejected: {exc}") from exc
        ctx.report_progress(1.0, f"align_view {key}: {out['status']}")
        return {"implementation": "classical", **out}


async def preload(cfg: Any, categories: Any) -> None:
    """Load the alignment's detector before a mission (off the event loop), so the first look does not wait."""
    vocab = categories.label_vocabulary() if categories is not None else []
    await asyncio.to_thread(_detector, cfg.detector, vocab, cfg.detector_args)


def align_view_classical(settings: SkillSettings, spec: SkillSpec) -> AlignSkill:
    return AlignSkill(settings)
