"""Structured run memory (shown to the model every turn).

The tools keep `progress`, `holding`, `pose` and `last_detections` up to date; the model owns
`agent` (write_memory) and `notes` (add_note). Sizes are capped so the prompt cannot grow without bound.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from .tools import ToolError

MAX_AGENT_CHARS = 4000
MAX_NOTE_CHARS = 300
MAX_NOTES = 40


class CapMemory:
    def __init__(self, totals: dict[str, int]) -> None:
        self.data: dict[str, Any] = {
            "progress": {"placed": {c: 0 for c in totals}, "total": dict(totals)},
            "holding": None,
            "pose": None,
            "last_detections": [],
            "agent": {},
            "notes": [],
        }

    def view(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)

    def write(self, key: Any, value: Any) -> None:
        if not isinstance(key, str) or not key:
            raise ToolError("write_memory: key must be a non-empty string")
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"write_memory: value must be JSON-serialisable ({exc})") from exc
        trial = {**self.data["agent"], key: copy.deepcopy(value)}
        if len(json.dumps(trial)) > MAX_AGENT_CHARS:
            raise ToolError(f"write_memory: memory['agent'] would exceed {MAX_AGENT_CHARS} characters; "
                            "overwrite or shorten older keys")
        self.data["agent"] = trial

    def note(self, text: Any) -> None:
        text = str(text).strip()[:MAX_NOTE_CHARS]
        if text:
            self.data["notes"] = (self.data["notes"] + [text])[-MAX_NOTES:]

    def placed(self, category: str) -> None:
        self.data["progress"]["placed"][category] = self.data["progress"]["placed"].get(category, 0) + 1

    def all_placed(self) -> bool:
        p = self.data["progress"]
        return all(p["placed"].get(c, 0) >= n for c, n in p["total"].items())

    def agent_text(self) -> str:
        return json.dumps({"agent": self.data["agent"], "notes": self.data["notes"]}, indent=1)
