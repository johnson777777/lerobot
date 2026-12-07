"""Pydantic models shared by the API, executor and controllers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

Environment = Literal["dummy", "paraflex", "real"]
ControllerMode = Literal["human", "script", "cap"]
# classical = rule-based code that commands the base itself (navigation skills; needs perception)
Implementation = Literal["mock", "teleop", "manual", "policy", "classical"]
Source = Literal["human", "script_controller", "cap_controller"]
Category = Literal["navigation", "alignment", "manipulation"]
ItemStatus = Literal[
    "PENDING",
    "RUNNING",
    "AWAITING_OPERATOR",
    "AWAITING_VERIFICATION",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "TIMED_OUT",
]
QueueState = Literal["idle", "running", "pause_requested", "paused", "stopped", "blocked", "completed"]
VerificationStatus = Literal["pending", "passed", "failed", "skipped"]
MissionStateName = Literal["running", "completed", "failed", "stopped"]

TERMINAL_STATUSES: frozenset[str] = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"})
OPERATOR_IMPLEMENTATIONS: frozenset[str] = frozenset({"teleop", "manual"})


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Action(BaseModel):
    """Public view of a registry entry (GET /api/actions)."""

    id: str
    display_name: str
    description: str
    parameters: dict[str, Any]
    implementations: list[Implementation]
    default_implementation: Implementation
    timeout_s: float
    verification: str
    category: Category


class Verification(BaseModel):
    method: str = "human"
    status: VerificationStatus = "pending"
    notes: str = ""
    verified_at: datetime | None = None


class ActionResult(BaseModel):
    execution_id: str
    action_id: str
    environment: str
    implementation: Implementation
    status: ItemStatus
    started_at: datetime
    ended_at: datetime | None = None
    duration_s: float | None = None
    verification: Verification = Field(default_factory=Verification)
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class QueueItem(BaseModel):
    item_id: str
    action_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    implementation: Implementation
    source: Source = "human"
    rationale: str | None = None
    status: ItemStatus = "PENDING"
    progress: float = 0.0
    message: str | None = None
    execution_id: str | None = None
    result: ActionResult | None = None


class Station(BaseModel):
    id: str
    label: str
    pose: dict[str, Any] | None = None  # unknown until the global camera is calibrated


class TaskMissionSpec(BaseModel):
    """Mission of the script controller (configs/missions.yaml): `settings` override `task:`
    config values (TaskConfig) for this mission."""

    id: str
    name: str
    description: str = ""
    controller: Literal["script", "cap"] = "script"
    settings: dict[str, Any] = Field(default_factory=dict)

    def summary(self) -> dict[str, str]:
        return {"id": self.id, "name": self.name, "description": self.description, "controller": self.controller}


class WorldBeliefs(BaseModel):
    environment: str
    station: str | None
    held_object: str | None = None
    objects: dict[str, str]  # on_table | held | in_basket | in_trash_bin | in_tool_bin | unknown
    provenance: str


class MissionState(BaseModel):
    mission_id: str
    state: MissionStateName = "running"
    step: int = 0
    last_decision: dict[str, Any] | None = None
    details: dict[str, Any] | None = None  # script controller: node, counts, end reason


# ---- request bodies -------------------------------------------------------


class EnqueueRequest(BaseModel):
    action_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    implementation: Implementation | None = None


class MoveRequest(BaseModel):
    index: int


class ExecutionRef(BaseModel):
    execution_id: str


class VerifyRequest(BaseModel):
    execution_id: str
    passed: bool
    notes: str | None = None


class BaseCommandRequest(BaseModel):
    vx: float = Field(allow_inf_nan=False, description="m/s, body frame")
    vy: float = Field(allow_inf_nan=False, description="m/s, body frame")
    wz: float = Field(allow_inf_nan=False, description="deg/s")
    ttl_ms: int = Field(gt=0)


class ControllerSelect(BaseModel):
    controller: ControllerMode


class EnvironmentSelect(BaseModel):
    environment: str


class MissionStart(BaseModel):
    mission_id: str
    competition: bool | None = None  # automatic verification (None = config default)


class InjectRequest(BaseModel):
    action_id: str
    mode: Literal["fail", "timeout", "none"]
