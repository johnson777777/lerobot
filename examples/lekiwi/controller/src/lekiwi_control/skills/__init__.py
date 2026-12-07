"""Skill factory: maps (registry entry, implementation) to a Skill object."""

from __future__ import annotations

import importlib
from typing import Any
from dataclasses import dataclass

from ..core.config import MockConfig
from ..core.registry import SkillSpec
from .base import Skill, SkillContext, SkillError
from .mock import MockSkill
from .operator import OperatorSkill, PolicySkill

__all__ = ["Skill", "SkillContext", "SkillError", "SkillSettings", "build_skill"]


@dataclass(frozen=True)
class SkillSettings:
    """Passed to `handlers` factories (registry `module:factory`)."""

    mock: MockConfig
    categories: Any = None  # perception.detections.CategoryMap (exact per-category instructions)
    slots: Any = None       # navigation.slots.SlotTable (seats on the ring)
    script: Any = None      # core.config.ScriptConfig (arm poses, VLA stop rule)
    vla: Any = None         # VLA provider (make/release), or a callable returning one / None


def _load_handler(path: str, settings: SkillSettings, spec: SkillSpec) -> Skill:
    module_name, _, attr = path.partition(":")
    factory = getattr(importlib.import_module(module_name), attr)
    return factory(settings, spec)


def build_skill(spec: SkillSpec, implementation: str, settings: SkillSettings | MockConfig) -> Skill:
    if isinstance(settings, MockConfig):
        settings = SkillSettings(mock=settings)
    handler = spec.handlers.get(implementation) or (spec.handler if implementation == "mock" else None)
    if handler:
        return _load_handler(handler, settings, spec)
    if implementation == "mock":
        m = settings.mock
        return MockSkill(m.min_duration_s, m.max_duration_s, m.progress_steps)
    if implementation in ("teleop", "manual"):
        return OperatorSkill(implementation)
    if implementation == "policy":
        return PolicySkill(spec.policy.checkpoint or spec.policy.model)
    raise ValueError(f"unknown implementation {implementation!r}")
