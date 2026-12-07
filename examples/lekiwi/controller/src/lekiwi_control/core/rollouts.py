"""Rollout log: one JSONL row per approach / pick attempt (CONTRACTS.md section 9).

Data for the learned reposition model (N2M-style, PLAN to-do 16): where the item
was relative to the robot, and what happened. Rows from mock skills or simulation
carry `physical_evidence: false`; they never count as real-robot results.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .schemas import utcnow

_log = logging.getLogger("lekiwi_control")

ROLLOUT_SCHEMA_VERSION = 1


class RolloutLog:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.rows: list[dict[str, Any]] = []  # in-memory copy of this process's rows (API/tests)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict[str, Any]) -> dict[str, Any]:
        row = {"schema": ROLLOUT_SCHEMA_VERSION, "ts": utcnow().isoformat(), **row}
        self.rows.append(row)
        if len(self.rows) > 5000:
            del self.rows[:1000]
        if self.path is not None:
            try:
                with self.path.open("a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
            except OSError as exc:  # logging must never break control flow
                _log.error("cannot write %s: %s", self.path, exc)
        return row
