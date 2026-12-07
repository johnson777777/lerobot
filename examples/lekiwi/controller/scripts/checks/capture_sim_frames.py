#!/usr/bin/env python
"""FREE. Save paraflex front + wrist frames with ground truth, for the detector / projection checks.

    MUJOCO_GL=egl python scripts/checks/capture_sim_frames.py            # -> outputs/frames/

The robot is placed (teleported, no driving) at: the centre facing 8 headings, and for every item
seat at its stopping distance and 0.25 m further back, facing it. The arm is folded (carry pose, as
while driving). Per frame: <name>_front.jpg, <name>_wrist.jpg, <name>.json with every seat object's
robot-frame position, distance, bearing and its box (3D bounds projected through the sim camera;
occlusion ignored), and the camera geometry. Simulation only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from lekiwi_control.cap.geometry import CameraGeometry  # noqa: E402
from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402


def object_truth(b, geom: CameraGeometry, slots, fwd: float, rx: float, ry: float) -> list[dict]:
    m, d = b.sim.model, b.sim.data
    c, s = math.cos(fwd), math.sin(fwd)
    out = []
    for seat in slots.seats:
        oid = b.cfg.objects.get(seat.name)
        if oid is None:
            continue
        bid = m.body(oid).id
        corners = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid:
                continue
            ctr, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            rot = d.geom_xmat[g].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        corners.append(d.geom_xpos[g] + rot @ (ctr + half * np.array([sx, sy, sz])))
        w = np.array(corners)
        rob = np.stack([c * (w[:, 0] - rx) + s * (w[:, 1] - ry), -s * (w[:, 0] - rx) + c * (w[:, 1] - ry), w[:, 2]], 1)
        pos = d.body(oid).xpos
        px, py = c * (pos[0] - rx) + s * (pos[1] - ry), -s * (pos[0] - rx) + c * (pos[1] - ry)
        ext = rob.max(0) - rob.min(0)
        entry = {"seat": seat.name, "object": oid, "label": seat.label, "category": seat.category,
                 "kind": "container" if seat.kind == "home" else "item", "x_m": round(float(px), 4), "y_m": round(float(py), 4),
                 "distance_m": round(float(math.hypot(px, py)), 4), "bearing_deg": round(math.degrees(math.atan2(py, px)), 2),
                 "size_wdh_m": [round(float(v), 4) for v in ext], "box": None}
        uv = geom.project(rob)
        if uv is not None:
            u0, v0 = uv.min(0)
            u1, v1 = uv.max(0)
            cu0, cv0, cu1, cv1 = max(0.0, u0), max(0.0, v0), min(geom.width, u1), min(geom.height, v1)
            full = max(1e-9, (u1 - u0) * (v1 - v0))
            if cu1 > cu0 and cv1 > cv0 and (cu1 - cu0) * (cv1 - cv0) >= 0.3 * full:
                entry["box"] = [round(cu0 / geom.width, 4), round(cv0 / geom.height, 4),
                                round(cu1 / geom.width, 4), round(cv1 / geom.height, 4)]
                entry["box_cut"] = bool(u0 < 0 or v0 < 0 or u1 > geom.width or v1 > geom.height)
                entry["box_px"] = [round(float(cu1 - cu0), 1), round(float(cv1 - cv0), 1)]
        out.append(entry)
    return out


async def main(a: argparse.Namespace) -> None:
    import cv2  # noqa: PLC0415

    cfg = load_config(ROOT / "configs" / "default.yaml", overrides={"paraflex": {"realtime": True}})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rt = Runtime(cfg)
    await rt.select_environment("paraflex")
    b = rt.paraflex_backend()
    try:
        await b.send_action(dict(cfg.script.poses["carry"]), owner="capture-script")   # fold the arm
        await asyncio.sleep(3.0)
        geom = CameraGeometry.from_mujoco(b.sim.model)
        cx, cy = b.start_xy
        poses: list[tuple[str, float, float, float]] = []
        for k in range(8):
            poses.append((f"centre_{45 * k:03d}", cx, cy, math.radians(90 + 45 * k + cfg.paraflex.start_yaw_deg)))
        for seat in rt.slots.items():
            sx, sy = b.seat_xy[seat.name]
            ux, uy = (sx - cx), (sy - cy)
            n = math.hypot(ux, uy)
            ux, uy = ux / n, uy / n
            for tag, r in (("stop", rt.slots.standoff(seat)), ("back", rt.slots.standoff(seat) + 0.25)):
                poses.append((f"{seat.name}_{tag}", sx - r * ux, sy - r * uy, math.atan2(uy, ux)))
        index = []
        for name, x, y, fwd in poses:
            with b.sim_lock:
                b.sim.set_base_pose(x, y, fwd - math.pi / 2)
            t_set = b.now()
            for _ in range(100):
                await asyncio.sleep(0.1)
                got = b.latest_frame("front")
                if got is not None and got[1] > t_set + 0.4:
                    break
            rx, ry, rfwd = b.robot_pose()
            with b.sim_lock:
                truth = object_truth(b, geom, rt.slots, rfwd, rx, ry)
            for cam in ("front", "wrist"):
                f = b.latest_frame(cam)
                if f is not None:
                    cv2.imwrite(str(out / f"{name}_{cam}.jpg"), cv2.cvtColor(f[0], cv2.COLOR_RGB2BGR),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            rec = {"name": name, "front": f"{name}_front.jpg", "wrist": f"{name}_wrist.jpg",
                   "robot_world": [round(rx, 4), round(ry, 4), round(math.degrees(rfwd), 2)],
                   "objects": truth, "note": "simulation ground truth; boxes ignore occlusion"}
            (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
            index.append(name)
            seen = [o["label"] for o in truth if o["box"]]
            print(f"{name:24s} in view: {', '.join(seen) or '-'}")
        (out / "index.json").write_text(json.dumps({
            "frames": index, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "geometry": {"width": geom.width, "height": geom.height, "fx": geom.fx, "fy": geom.fy, "cx": geom.cx,
                         "cy": geom.cy, "R": geom.R.round(6).tolist(), "t": geom.t.round(6).tolist()}}, indent=1))
        print(f"{len(index)} frames -> {out}")
    finally:
        await rt.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "frames"))
    asyncio.run(main(ap.parse_args()))
