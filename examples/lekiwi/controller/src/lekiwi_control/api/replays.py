"""Read CaP run logs for the dashboard's replay page (web/replay.html).

A run is <log_dir>/<run_id>.jsonl (start line, one line per turn, end line; see cap_controller) and,
when cameras were recorded, <log_dir>/<run_id>/frames.jsonl + frames/<camera>/<n:05d>.jpg (cap/recorder.py).
Older logs (no end line, no tool-call times, no frames) still load: the page shows what there is.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..core.errors import NotFound

_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


def _check(name: str, what: str) -> str:
    if not _NAME.match(name) or name.startswith("."):
        raise NotFound(f"no such {what}: {name!r}")
    return name


def _lines(path: Path) -> list[dict[str, Any]]:
    out = []
    for ln in path.read_text().splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue   # a run still being written may end in a partial line
    return out


def _summary(path: Path) -> dict[str, Any]:
    lines = _lines(path)
    start = next((e for e in lines if e.get("kind") == "start"), {})
    end = next((e for e in reversed(lines) if e.get("kind") == "end"), None)
    turns = [e for e in lines if e.get("kind") == "turn"]
    stats = (end or {}).get("stats") or {}
    cost = next((e.get("cost_usd") for e in reversed(lines) if e.get("cost_usd") is not None), None)
    frames = path.with_suffix("") / "frames.jsonl"
    return {
        "run_id": start.get("run_id") or path.stem,
        "ts": float(start["ts"]) if start.get("ts") else path.stat().st_mtime,
        "llm": start.get("llm"),
        "environment": start.get("environment"),
        "turns": len(turns),
        "duration_s": max((float(e.get("elapsed_s") or 0) for e in lines), default=0.0),
        "sorted": stats.get("sorted"),
        "end_reason": stats.get("end_reason") or (end or {}).get("reason"),
        "cost_usd": cost,
        "has_frames": frames.is_file(),
        "finished": end is not None,
    }


def list_runs(log_dir: Path) -> list[dict[str, Any]]:
    """Every run log in `log_dir`, newest first."""
    if not log_dir.is_dir():
        return []
    runs = []
    for p in log_dir.glob("*.jsonl"):
        try:
            runs.append(_summary(p))
        except (OSError, ValueError):
            continue
    return sorted(runs, key=lambda r: r["ts"], reverse=True)


def load_run(log_dir: Path, run_id: str) -> dict[str, Any]:
    """The whole run: start (with the system prompt), turns, end, and the recorded frame index
    {camera: [[n, t], ...]} sorted by time."""
    path = log_dir / f"{_check(run_id, 'run')}.jsonl"
    if not path.is_file():
        raise NotFound(f"no such run: {run_id!r}")
    lines = _lines(path)
    frames: dict[str, list[list[float]]] = {}
    fpath = log_dir / run_id / "frames.jsonl"
    if fpath.is_file():
        for f in _lines(fpath):
            frames.setdefault(str(f["cam"]), []).append([int(f["n"]), float(f["t"])])
        for v in frames.values():
            v.sort(key=lambda x: x[1])
    return {
        "summary": _summary(path),
        "start": next((e for e in lines if e.get("kind") == "start"), {}),
        "turns": [e for e in lines if e.get("kind") in ("turn", "llm_error")],
        "end": next((e for e in reversed(lines) if e.get("kind") == "end"), None),
        "frames": frames,
    }


def frame_path(log_dir: Path, run_id: str, camera: str, n: int) -> Path:
    p = log_dir / _check(run_id, "run") / "frames" / _check(camera, "camera") / f"{int(n):05d}.jpg"
    if not p.is_file():
        raise NotFound(f"no frame {n} of {camera} in {run_id}")
    return p
