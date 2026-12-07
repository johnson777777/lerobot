"""Event bus: in-memory log/decision history, JSONL append, WebSocket fan-out."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from .schemas import utcnow

Level = Literal["info", "warn", "error"]
LogSource = Literal["executor", "controller", "api", "skill", "backend"]

_log = logging.getLogger("lekiwi_control")


class EventBus:
    def __init__(self, jsonl_path: Path | None, memory_limit: int = 1000) -> None:
        self._jsonl_path = jsonl_path
        self.logs: deque[dict[str, Any]] = deque(maxlen=memory_limit)
        self.decisions: deque[dict[str, Any]] = deque(maxlen=memory_limit)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._snapshot_provider: Callable[[], dict[str, Any]] | None = None
        self._flush_scheduled = False
        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    # -- subscription -------------------------------------------------------
    def set_snapshot_provider(self, provider: Callable[[], dict[str, Any]]) -> None:
        self._snapshot_provider = provider

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def _publish(self, message: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                _log.warning("dropping event for slow websocket client")

    # -- producers ------------------------------------------------------------
    def log(self, level: Level, source: LogSource, message: str, data: dict[str, Any] | None = None) -> None:
        entry = {"ts": utcnow().isoformat(), "level": level, "source": source, "message": message, "data": data or {}}
        self.logs.append(entry)
        self._append_jsonl("log", entry)
        self._publish({"type": "log", "data": entry})
        _log.info("[%s] %s", source, message)

    def decision(self, entry: dict[str, Any]) -> None:
        self.decisions.append(entry)
        self._append_jsonl("decision", entry)
        self._publish({"type": "decision", "data": entry})

    def changed(self) -> None:
        """Schedule one snapshot broadcast (coalesced within the current loop iteration)."""
        if self._flush_scheduled or not self._subscribers:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._flush_scheduled = True
        loop.call_soon(self._flush)

    def _flush(self) -> None:
        self._flush_scheduled = False
        if self._snapshot_provider is not None and self._subscribers:
            self._publish({"type": "snapshot", "data": self._snapshot_provider()})

    def _append_jsonl(self, kind: str, entry: dict[str, Any]) -> None:
        if self._jsonl_path is None:
            return
        try:
            with self._jsonl_path.open("a") as f:
                f.write(json.dumps({"type": kind, **entry}, default=str) + "\n")
        except OSError as exc:  # logging must never break control flow
            _log.error("cannot write %s: %s", self._jsonl_path, exc)
