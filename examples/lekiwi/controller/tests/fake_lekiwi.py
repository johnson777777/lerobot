"""Fake of LeRobot 0.7 `LeKiwiClient` (lerobot/robots/lekiwi/lekiwi_client.py).

Mimics the parts the real backend uses (docs/REAL_BACKEND.md):
- `connect()` / `disconnect()` / `is_connected`, `get_observation()`, `send_action()`.
- Observation keys: six `arm_*.pos`, `x.vel`, `y.vel`, `theta.vel`, `observation.state`,
  plus one (H, W, 3) frame per camera (`front` (480, 640, 3), `wrist` (640, 480, 3)).
- When no new message arrived, `get_observation()` returns the same dict object as before.
Frames are `FakeFrame` objects with a `.shape` (numpy is not a project dependency).
Records every send so tests can assert nothing was ever commanded.
"""

from __future__ import annotations

import threading
from typing import Any

ARM_KEYS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
            "arm_wrist_flex.pos", "arm_wrist_roll.pos", "arm_gripper.pos")
BASE_KEYS = ("x.vel", "y.vel", "theta.vel")
CAMERA_SHAPES = {"front": (480, 640, 3), "wrist": (640, 480, 3)}


class FakeFrame:
    def __init__(self, shape: tuple[int, int, int], seq: int) -> None:
        self.shape = shape
        self.seq = seq


class FakeLeKiwiClient:
    def __init__(self, cfg: Any, fail_connect: str | None = None, follow_arm: bool = False) -> None:
        self.cfg = cfg
        self.follow_arm = follow_arm  # True: the arm reports the last commanded joint targets (script dry runs)
        self._arm_cmd: dict[str, float] = {}
        self.remote_ip = cfg.remote_ip
        self.fail_connect = fail_connect
        self.is_connected = False
        self.producing = True  # host keeps publishing; set False to simulate a stalled link
        self.sent_actions: list[dict] = []
        self.connect_calls = self.disconnect_calls = self.observe_calls = 0
        self.seq = 0
        self._last: dict[str, Any] = {}
        self._mu = threading.Lock()

    def connect(self) -> None:
        self.connect_calls += 1
        if self.fail_connect:
            raise ConnectionError(self.fail_connect)  # real: DeviceNotConnectedError after connect_timeout_s
        self.is_connected = True

    def _message(self) -> dict[str, Any]:
        self.seq += 1
        obs: dict[str, Any] = {k: float(i) + self.seq / 1000 for i, k in enumerate(ARM_KEYS)}
        obs.update(self._arm_cmd)
        obs.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        obs["observation.state"] = [obs[k] for k in (*ARM_KEYS, *BASE_KEYS)]
        for name, shape in CAMERA_SHAPES.items():
            obs[name] = FakeFrame(shape, self.seq)
        return obs

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise RuntimeError("FakeLeKiwiClient is not connected. Run `.connect()` first.")
        with self._mu:
            self.observe_calls += 1
            if self.producing:
                self._last = self._message()
            return self._last  # same object when nothing new arrived, like the real client

    def send_action(self, action: dict) -> dict:
        self.sent_actions.append(dict(action))
        if self.follow_arm:
            with self._mu:
                self._arm_cmd.update({k: float(v) for k, v in action.items() if k in ARM_KEYS})
        return dict(action)

    def disconnect(self) -> None:
        if not self.is_connected:
            raise RuntimeError("FakeLeKiwiClient is not connected.")
        self.disconnect_calls += 1
        self.is_connected = False


class FakeFactory:
    """`client_factory` for RealLeKiwiBackend; keeps every client it built."""

    def __init__(self, fail_connect: str | None = None, follow_arm: bool = False) -> None:
        self.fail_connect = fail_connect
        self.follow_arm = follow_arm
        self.clients: list[FakeLeKiwiClient] = []

    def __call__(self, cfg: Any) -> FakeLeKiwiClient:
        client = FakeLeKiwiClient(cfg, self.fail_connect, self.follow_arm)
        self.clients.append(client)
        return client

    @property
    def sent_actions(self) -> list[dict]:
        return [a for c in self.clients for a in c.sent_actions]


def fake_jpeg(frame: Any, quality: int, max_width: int | None) -> bytes:
    """Injectable encoder: deterministic bytes framed like a JPEG (SOI ... EOI)."""
    return b"\xff\xd8" + f"fake {frame.shape} seq={frame.seq} q={quality} w={max_width}".encode() + b"\xff\xd9"
