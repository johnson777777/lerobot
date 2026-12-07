"""Camera recording of a CaP run for the dashboard's replay page.

Every 1/fps seconds the latest frame of each configured camera is saved as a JPEG:
    <run_dir>/frames/<camera>/<n:05d>.jpg
and indexed, one JSON line per frame, in <run_dir>/frames.jsonl: {"cam", "n", "t"}, with t in seconds
since the run started (the same clock as "elapsed_s" and the tool-call times in the run log).
A frame that has not changed since the last sample (the same object) is not saved again.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


class FrameRecorder:
    def __init__(self, run_dir: Path, cameras: list[str], fps: float, frame: Callable[[str], Any],
                 encode: Callable[[Any, int, int | None], bytes], elapsed: Callable[[], float],
                 max_width: int = 480, quality: int = 70) -> None:
        self.dir, self.cameras, self.period = run_dir, list(cameras), 1.0 / fps
        self._frame, self._encode, self._elapsed = frame, encode, elapsed
        self.max_width, self.quality = max_width, quality
        self.count: dict[str, int] = {}
        self._last: dict[str, Any] = {}   # last saved frame object per camera
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._task = asyncio.get_running_loop().create_task(self._run())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _run(self) -> None:
        index = self.dir / "frames.jsonl"
        while True:
            t = round(self._elapsed(), 3)
            for cam in self.cameras:
                try:
                    fr = self._frame(cam)
                except Exception:  # noqa: BLE001 - a camera hiccup must not stop the run
                    fr = None
                if fr is None or self._last.get(cam) is fr:
                    continue
                self._last[cam] = fr
                try:
                    data = await asyncio.to_thread(self._encode, fr, self.quality, self.max_width)
                except Exception:  # noqa: BLE001
                    continue
                n = self.count.get(cam, 0)
                d = self.dir / "frames" / cam
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{n:05d}.jpg").write_bytes(data)
                self.count[cam] = n + 1
                with index.open("a") as f:
                    f.write(json.dumps({"cam": cam, "n": n, "t": t}) + "\n")
            await asyncio.sleep(self.period)
