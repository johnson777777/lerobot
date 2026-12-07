"""Per-environment world-state beliefs.

Beliefs change only through `apply_effects`, which the executor calls after a
*passed* verification. In the dummy environment these are dummy beliefs, not
physical facts; provenance says so.
"""

from __future__ import annotations

from typing import Any

from .registry import Condition
from .schemas import WorldBeliefs


def _resolve(value: Any, params: dict[str, Any]) -> Any:
    """`$name` -> the parameter's value; "in_{station}_bin" -> formatted with the parameters."""
    if isinstance(value, str) and value.startswith("$"):
        return params.get(value[1:])
    if isinstance(value, str) and "{" in value:
        try:
            return value.format_map(params)
        except (KeyError, ValueError):
            return value
    return value


# Environments whose objects are discovered at run time (no fixed object list).
DISCOVERED_OBJECT_ENVIRONMENTS: frozenset[str] = frozenset()  # world.objects lists them (empty: none tracked)


class WorldStateStore:
    def __init__(self, objects: list[str], initial_station: str | None) -> None:
        self._objects = list(objects)
        self._initial_station = initial_station
        self._beliefs: dict[str, WorldBeliefs] = {}

    def _initial(self, environment: str) -> WorldBeliefs:
        if environment == "dummy":
            provenance = "dummy beliefs (not physical)"
        elif environment == "paraflex":
            provenance = "paraflex beliefs from verified results (simulation, not physical)"
        elif environment == "real":
            provenance = "real: human-verified beliefs"
        else:
            provenance = f"{environment} beliefs from human-verified results"
        return WorldBeliefs(
            environment=environment,
            station=self._initial_station,
            held_object=None,
            objects={} if environment in DISCOVERED_OBJECT_ENVIRONMENTS else {o: "on_table" for o in self._objects},
            provenance=provenance,
        )

    def get(self, environment: str) -> WorldBeliefs:
        if environment not in self._beliefs:
            self._beliefs[environment] = self._initial(environment)
        return self._beliefs[environment]

    def reset(self, environment: str) -> WorldBeliefs:
        self._beliefs[environment] = self._initial(environment)
        return self._beliefs[environment]

    def unmet_preconditions(
        self, environment: str, conditions: list[Condition], params: dict[str, Any]
    ) -> list[str]:
        w = self.get(environment)
        unmet: list[str] = []
        for c in conditions:
            value = _resolve(c.value, params)
            if c.kind == "gripper_empty" and w.held_object is not None:
                unmet.append(f"gripper not empty (holding {w.held_object})")
            elif c.kind == "holding" and w.held_object != value:
                unmet.append(f"not holding {value} (holding {w.held_object})")
            elif c.kind == "at_station" and w.station != value:
                unmet.append(f"not at station {value} (at {w.station})")
            elif c.kind == "object_state":
                for obj, state in (value or {}).items():
                    obj, state = _resolve(obj, params), _resolve(state, params)
                    if w.objects.get(obj) != state:
                        unmet.append(f"{obj} is {w.objects.get(obj)}, expected {state}")
        return unmet

    def apply_effects(self, environment: str, effects: list[Condition], params: dict[str, Any]) -> WorldBeliefs:
        w = self.get(environment).model_copy(deep=True)
        for e in effects:
            value = _resolve(e.value, params)
            if e.kind == "station":
                w.station = value
            elif e.kind == "holding":
                w.held_object = value
                w.objects[value] = "held"
            elif e.kind == "held_object":
                w.held_object = value
            elif e.kind == "object_state":
                for obj, state in (value or {}).items():
                    w.objects[_resolve(obj, params)] = _resolve(state, params)
        self._beliefs[environment] = w
        return w
