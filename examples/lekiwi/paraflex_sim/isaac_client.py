"""The sim of nav_pipeline.py served by Isaac Sim (`isaac_server.py`): the calibrated scene of the brev package
(cameras of 2026-12-06/07, arm offset set H) instead of the MuJoCo port.

    python nav_pipeline.py --isaac localhost:6100 ...

The pipeline keeps its MuJoCo sim for what needs no physics and no images (the config, layouts, footprints); every
call that reads the world goes to the server: reset, step, render, state, poses, contacts, the camera models (read
from the Isaac cameras, principal point included) and the robot's own pixels.
"""

from __future__ import annotations

import os
from multiprocessing.connection import Client

import cv2
import numpy as np
from nav_box import FrontCamera
from paraflex_env import JPEG_QUALITY

AUTHKEY = os.environ.get("NAV_ISAAC_AUTHKEY", "paraflex-nav").encode()


class IsaacSim:
    """Same calls as ParaFlexLeKiwiSim, as far as nav_pipeline.py uses them."""

    def __init__(self, address: str, mj, jpeg: bool = True):
        host, port = address.rsplit(":", 1)
        self.conn = Client((host, int(port)), authkey=AUTHKEY)
        self.cfg = (
            mj.cfg
        )  # the arena config (layouts, pairing, footprints); the server has the scene of the same
        self.jpeg = jpeg
        self.info = self._call("info")
        self.fps = self.info["fps"]

    def _call(self, name: str, *args, **kwargs):
        self.conn.send((name, args, kwargs))
        ok, out = self.conn.recv()
        if not ok:
            raise RuntimeError(f"isaac_server {name}: {out}")
        return out

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> IsaacSim:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------------------------------------ world
    def reset(self, layout=None, robot_pose=None, settle_s: float = 0.5, seed=None) -> None:
        self._call(
            "reset",
            layout={k: list(map(float, v)) for k, v in (layout or {}).items()},
            robot_pose=None if robot_pose is None else list(map(float, robot_pose)),
            settle_s=settle_s,
        )

    def step(self, action, render: bool = True) -> dict:
        obs = self._call("step", {k: float(v) for k, v in action.items()})
        if render:
            for cam in ("front", "wrist"):
                obs[cam] = self.render(cam)
        return obs

    def state_vector(self) -> np.ndarray:
        return np.asarray(self._call("state_vector"), dtype=np.float32)

    @property
    def base_pose(self) -> tuple[float, float, float]:
        return tuple(self._call("base_pose"))

    def object_pose(self, oid: str) -> tuple[np.ndarray, np.ndarray]:
        pos, quat = self._call("object_pose", oid)
        return np.asarray(pos), np.asarray(quat)

    def robot_contacts(self) -> set[str]:
        return set(self._call("robot_contacts"))

    # ------------------------------------------------------------------------------------------------ cameras
    def render(self, cam: str) -> np.ndarray:
        img = self._call("render", cam)
        if self.jpeg and cam != "overview":  # as the MuJoCo sim: the robot sends JPEG images
            ok, buf = cv2.imencode(
                ".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return img

    def camera_model(self, cam: str) -> FrontCamera:
        """Pinhole model of `cam` in the base frame for the robot's pose now (x right, y forward, z up from the base
        origin; camera x right, y up, looking along -z), principal point included."""
        d = self._call("camera_model", cam)
        c = FrontCamera.__new__(FrontCamera)
        c.w, c.h, c.f, c.cx, c.cy = d["w"], d["h"], d["f"], d["cx"], d["cy"]
        c.r_bc, c.t_bc, c.root_z = np.asarray(d["r_bc"]), np.asarray(d["t_bc"]), d["root_z"]
        return c

    def robot_mask(self, cam: str) -> np.ndarray:
        """The robot's own pixels in `cam` now (its image with the robot shown against one with it hidden)."""
        return np.asarray(self._call("robot_mask", cam), dtype=bool)

    # ------------------------------------------------------------------------------------------------ skills
    def reset_contacts(self, carry: str | None = None) -> None:
        """Contacts from now on; carry = the held object (it and the gripper's touches of it do not count)."""
        self._call("reset_judge", carry)

    def skill_begin(self, kind: str, oid: str, container: str) -> dict:
        """The package's scripted grab of `oid` (kind 'grab') or place into `container` (kind 'place')."""
        return self._call("skill_begin", kind, oid, container)

    def skill_step(self) -> dict:
        """One 30 Hz step of the skill: phase, grab_ok, success, the judge's reason, the controller's log."""
        return self._call("skill_step")

    def judge_begin(self, kind: str, oid: str, container: str) -> dict:
        """The package's judge of the grab ('grab') or the place ('place') on the plain steps that follow."""
        return self._call("judge_begin", kind, oid, container)

    def judge_status(self) -> dict:
        return self._call("judge_status")

    def judge_end(self) -> None:
        self._call("judge_end")
