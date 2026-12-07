"""Skill registry loaded from configs/skills.yaml.

Preconditions and effects are small declarative conditions interpreted by
`core.world_state`; adding a skill needs only YAML (plus an optional handler).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .config import read_yaml_list
from .errors import InvalidInput
from .schemas import Action, Category, Implementation, Station

PRECONDITION_KINDS = {"gripper_empty", "holding", "at_station", "object_state"}
EFFECT_KINDS = {"station", "holding", "held_object", "object_state"}


class Condition(BaseModel):
    kind: str
    value: Any = None

    @classmethod
    def parse(cls, raw: Any) -> Condition:
        if isinstance(raw, str):
            return cls(kind=raw)
        if isinstance(raw, dict) and len(raw) == 1:
            ((kind, value),) = raw.items()
            return cls(kind=str(kind), value=value)
        raise ValueError(f"condition must be a string or a single-key mapping, got {raw!r}")


class PolicyConfig(BaseModel):
    """CONTRACTS.md section 2: per-skill checkpoint or shared VLA + language instruction."""

    kind: Literal["checkpoint", "vla"] = "checkpoint"
    checkpoint: str | None = None   # kind=checkpoint
    model: str | None = None        # kind=vla: shared VLA id, loaded once
    instruction: str | None = None  # kind=vla: template, e.g. "pick up the {label}"

    @property
    def configured(self) -> bool:
        return bool(self.checkpoint if self.kind == "checkpoint" else self.model)


class SkillSpec(BaseModel):
    id: str
    display_name: str
    description: str = ""
    category: Category
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    preconditions: list[Condition] = Field(default_factory=list)
    effects: list[Condition] = Field(default_factory=list)
    implementations: list[Implementation]
    default_implementation: Implementation
    environments: list[str] = Field(default_factory=lambda: ["dummy"])
    timeout_s: float = Field(gt=0)
    verification: str = "human"
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    handler: str | None = None  # optional "module:factory" for the mock implementation
    handlers: dict[str, str] = Field(default_factory=dict)  # implementation -> "module:factory"

    @field_validator("preconditions", "effects", mode="before")
    @classmethod
    def _parse_conditions(cls, value: Any) -> list[Condition]:
        return [c if isinstance(c, Condition) else Condition.parse(c) for c in (value or [])]

    @model_validator(mode="after")
    def _check(self) -> SkillSpec:
        if self.default_implementation not in self.implementations:
            raise ValueError(f"{self.id}: default_implementation not in implementations")
        for c in self.preconditions:
            if c.kind not in PRECONDITION_KINDS:
                raise ValueError(f"{self.id}: unknown precondition {c.kind!r}")
        for c in self.effects:
            if c.kind not in EFFECT_KINDS:
                raise ValueError(f"{self.id}: unknown effect {c.kind!r}")
        if "classical" in self.implementations and "classical" not in self.handlers:
            raise ValueError(f"{self.id}: implementation 'classical' needs handlers.classical")
        if self.parameters.get("type", "object") != "object":
            raise ValueError(f"{self.id}: parameters schema must be an object")
        return self

    def to_action(self) -> Action:
        return Action(
            id=self.id,
            display_name=self.display_name,
            description=self.description,
            parameters=self.parameters,
            implementations=self.implementations,
            default_implementation=self.default_implementation,
            timeout_s=self.timeout_s,
            verification=self.verification,
            category=self.category,
        )


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def validate_parameters(schema: dict[str, Any], params: dict[str, Any]) -> None:
    """Minimal JSON-schema check (object with typed/enum properties). Raises InvalidInput."""
    props: dict[str, Any] = schema.get("properties", {}) or {}
    for name in schema.get("required", []) or []:
        if name not in params:
            raise InvalidInput(f"missing parameter {name!r}")
    for name, value in params.items():
        if name not in props:
            raise InvalidInput(f"unknown parameter {name!r}")
        prop = props[name]
        expected = prop.get("type")
        if expected in _JSON_TYPES:
            ok = isinstance(value, _JSON_TYPES[expected])
            if expected in ("integer", "number") and isinstance(value, bool):
                ok = False
            if not ok:
                raise InvalidInput(f"parameter {name!r} must be {expected}")
        if "enum" in prop and value not in prop["enum"]:
            raise InvalidInput(f"parameter {name!r}: {value!r} is not one of {prop['enum']}")


class Registry:
    def __init__(self, skills: list[SkillSpec], stations: list[Station]) -> None:
        self.stations = stations
        self._skills = {s.id: s for s in skills}
        if len(self._skills) != len(skills):
            raise ValueError("duplicate skill id in registry")

    @classmethod
    def load(cls, skills_path: Path, stations_path: Path) -> Registry:
        stations = [Station.model_validate(s) for s in read_yaml_list(stations_path, "stations")]
        station_ids = [s.id for s in stations]
        skills = []
        for raw in read_yaml_list(skills_path, "skills"):
            raw = copy.deepcopy(raw)
            for prop in (raw.get("parameters") or {}).get("properties", {}).values():
                if prop.pop("enum_from", None) == "stations":
                    prop["enum"] = list(station_ids)
            skills.append(SkillSpec.model_validate(raw))
        return cls(skills, stations)

    def get(self, action_id: str) -> SkillSpec | None:
        return self._skills.get(action_id)

    def require(self, action_id: str) -> SkillSpec:
        spec = self._skills.get(action_id)
        if spec is None:
            raise InvalidInput(f"unknown action {action_id!r}")
        return spec

    def all(self) -> list[SkillSpec]:
        return list(self._skills.values())

    def actions(self) -> list[Action]:
        return [s.to_action() for s in self._skills.values()]
