#!/usr/bin/env python
"""FREE. Render a YOLO training set of paraflex front-camera frames with exact boxes. Simulation only.

    MUJOCO_GL=egl python scripts/checks/yolo_sim_dataset.py --n 1500   # -> outputs/yolo_sim/

The sim is built and driven in THIS thread (no Runtime worker, no physics while capturing): every
`--per-layout` frames a new object layout, then per frame the robot is teleported and the scene
re-posed with mj_forward only, rendered (front) and segmented.

Layouts (alternating): the ring of configs/slots.yaml, rotated at random, items shuffled over the
item seats, radius and position jittered, random item yaw; or the teammate's wall layout
(paraflex_sim/arena.py sample_arena_layout). Robot poses: about 2/3 (`--aim`) aimed at an object
(0.35-0.9 m from it, facing it +-25 deg), the rest anywhere on the floor with any heading; the robot
circle keeps clear of the walls and the objects. Arm: the carry pose (driving), `--home-frac` home.

Boxes: the 3D bounds projection of capture_sim_frames.object_truth() decides whether an object is
in view (>= 30 % of its projected box inside the image); the box written is the bounding box of
its VISIBLE pixels in a segmentation render, so occlusion is handled exactly (tighter than the
held-out GT boxes, which are 3D bounds and ignore occlusion). Dropped: < --min-px visible pixels or
a box < 3 px wide or tall. Photometric augmentation is left to ultralytics.

Output: images/{train,val}, labels/{train,val} (class cx cy w h, normalised), data.yaml, meta.jsonl.
Do not train on outputs/frames (the held-out set). Simulation boxes say nothing about real images.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from capture_sim_frames import object_truth  # noqa: E402
from lekiwi_control.backends.paraflex import ARM_JOINTS, CONTAINERS, GRIPPER_KEY, ParaflexBackend  # noqa: E402
from lekiwi_control.cap.geometry import CameraGeometry  # noqa: E402
from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.navigation.slots import SlotTable  # noqa: E402
from lekiwi_control.perception.detections import CategoryMap  # noqa: E402

NAMES = ["blue box", "blue marker", "box cutter", "green box", "phillips screwdriver", "red marker", "screw",
         "slotted screwdriver", "white bin"]
ROBOT_R = 0.21          # sim robot boundary_radius 0.19 (arena_final) + 2 cm, as arena.py
HALF = 0.9              # arena inner half size (arena_final.yaml inner_size 1.8 x 1.8)


def obj_radius(sim, oid: str) -> float:
    """Half the diagonal of the object's world xy bounds (current pose)."""
    m, d = sim.model, sim.data
    bid = m.body(oid).id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != bid:
            continue
        ctr, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        rot = d.geom_xmat[g].reshape(3, 3)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append((d.geom_xpos[g] + rot @ (ctr + half * np.array([sx, sy, sz])))[:2])
    p = np.array(pts)
    return float(np.linalg.norm(p.max(0) - p.min(0)) / 2) if len(p) else 0.05


def ring_layout(b, rng) -> dict[str, tuple[float, float, float]]:
    seats = b.seats
    items = [s for s in seats if s.kind != "home"]
    perm = rng.permutation(len(items))
    rot = rng.uniform(0, 360)
    cx, cy = rng.uniform(-0.1, 0.1, 2)
    out = {}
    for s in seats:
        src = s if s.kind == "home" else items[perm[items.index(s)]]   # which object sits on seat s
        oid = b.cfg.objects.get(src.name)
        if oid is None:
            continue
        r = s.distance_m * rng.uniform(0.85, 1.25)
        a = math.radians(rot + 90.0 + s.heading_deg + rng.uniform(-6, 6))
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        ray = math.degrees(math.atan2(y - cy, x - cx))
        yaw = ray - 90.0 + rng.uniform(-15, 15) if oid in CONTAINERS else rng.uniform(-180, 180)
        out[oid] = (float(np.clip(x, -0.8, 0.8)), float(np.clip(y, -0.8, 0.8)), yaw)
    return out


def sample_pose(rng, objs: dict[str, tuple[float, float, float]], aim: bool, tries: int = 400):
    """Robot (x, y, forward heading rad) clear of walls and objects; aimed at an object if `aim`."""
    ids = list(objs)
    for _ in range(tries):
        if aim:
            oid = ids[rng.integers(len(ids))]
            ox, oy, _ = objs[oid]
            d, a = rng.uniform(0.35, 0.9), rng.uniform(0, 2 * math.pi)
            x, y = ox - d * math.cos(a), oy - d * math.sin(a)
            fwd = a + math.radians(rng.uniform(-25, 25))
        else:
            x, y = rng.uniform(-HALF + ROBOT_R, HALF - ROBOT_R, 2)
            fwd = rng.uniform(-math.pi, math.pi)
        if abs(x) > HALF - ROBOT_R or abs(y) > HALF - ROBOT_R:
            continue
        if all(math.hypot(x - ox, y - oy) >= ROBOT_R + r for ox, oy, r in objs.values()):
            return x, y, fwd
    return None


def main(a: argparse.Namespace) -> None:
    import cv2  # noqa: PLC0415
    import mujoco  # noqa: PLC0415

    cfg = load_config(ROOT / "configs" / "default.yaml", overrides={"paraflex": {"cameras": ["front"]}})
    slots = SlotTable.load(cfg.resolve(cfg.paths.slots), CategoryMap.load(cfg.resolve(cfg.paths.categories)))
    b = ParaflexBackend(cfg.paraflex, ROOT, seats=list(slots.seats))
    pe = b._import_sim()
    sys.path.insert(0, str(Path(pe.__file__).parent))
    import arena  # noqa: PLC0415  (teammate's wall-layout sampler)

    sim = b.sim = pe.ParaFlexLeKiwiSim(cfg.paraflex.scene, fps=cfg.paraflex.fps, cameras=("front",), jpeg=True)
    b._pe = pe
    b._reset_world()
    m, dat = sim.model, sim.data
    geom = CameraGeometry.from_mujoco(m)

    # arm poses: drive the sim arm once to each named pose, remember the joint + jaw qpos
    arm_q: dict[str, np.ndarray] = {}
    qadr = [*sim._arm_qadr, sim._jaw_qadr, sim._jaw_r_qadr]
    for pose in ("home", "carry"):
        act = {k: v for k, v in cfg.script.poses[pose].items() if k in ARM_JOINTS or k == GRIPPER_KEY}
        for _ in range(90):
            sim.step({**act, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, render=False)
        arm_q[pose] = dat.qpos[qadr].copy()

    # geoms of every labelled object (child bodies included), for the visible-pixel boxes
    oid_label = {b.cfg.objects[s.name]: s.label for s in slots.seats if s.name in b.cfg.objects}
    oid_geoms = {oid: [g for g in range(m.ngeom) if sim._root_name(int(m.geom_bodyid[g])) == oid] for oid in oid_label}
    extra = [o for o in sim._object_ids() if o not in oid_label]

    out = Path(a.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    meta = (out / "meta.jsonl").open("w")
    counts = dict.fromkeys(NAMES, 0)
    dropped = {"tiny": 0, "occluded": 0}
    t0 = time.time()
    i = 0
    layout_no = 0
    while i < a.n:
        kind = "ring" if layout_no % 2 == 0 else "wall"
        layout_no += 1
        if kind == "ring":
            lay = ring_layout(b, rng)
            for j, oid in enumerate(extra):
                lay[oid] = (-0.75 + 0.15 * j, -0.8, 0.0)   # unseated objects parked on the south wall, as the backend
        else:
            res = arena.sample_arena_layout(sim, rng)
            if res is None:
                continue
            lay = {k: tuple(v) for k, v in res["objects"].items()}
        for oid, (x, y, yaw) in lay.items():
            sim.set_object_pose(oid, x, y, yaw)
        mujoco.mj_forward(m, dat)
        objs = {oid: (*lay[oid][:2], obj_radius(sim, oid)) for oid in lay}
        for _ in range(a.per_layout):
            if i >= a.n:
                break
            pose = sample_pose(rng, objs, aim=rng.random() < a.aim)
            if pose is None:
                continue
            x, y, fwd = pose
            arm = "home" if rng.random() < a.home_frac else "carry"
            dat.qpos[qadr] = arm_q[arm]
            sim.set_base_pose(x, y, fwd - math.pi / 2)
            mujoco.mj_forward(m, dat)
            img = sim.render("front")
            seg = sim.segment("front")
            ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], m.ngeom)
            truth = object_truth(b, geom, slots, fwd, x, y)
            lines, objs_rec = [], []
            H, W = ids.shape
            for o in truth:
                if not o["box"]:
                    continue
                k = NAMES.index(o["label"])
                mask = np.isin(ids, oid_geoms[o["object"]])
                n_px = int(mask.sum())
                if n_px < a.min_px:
                    dropped["occluded"] += 1
                    continue
                vv, uu = np.nonzero(mask)
                u0, u1, v0, v1 = uu.min(), uu.max() + 1, vv.min(), vv.max() + 1
                if u1 - u0 < 3 or v1 - v0 < 3:
                    dropped["tiny"] += 1
                    continue
                lines.append(f"{k} {(u0 + u1) / 2 / W:.6f} {(v0 + v1) / 2 / H:.6f} {(u1 - u0) / W:.6f} {(v1 - v0) / H:.6f}")
                counts[o["label"]] += 1
                objs_rec.append({"label": o["label"], "px": n_px, "box_px": [int(u0), int(v0), int(u1), int(v1)],
                                 "distance_m": o["distance_m"]})
            split = "val" if rng.random() < a.val_frac else "train"
            name = f"sim_{i:05d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            meta.write(json.dumps({"name": name, "split": split, "layout": kind, "arm": arm,
                                   "robot": [round(x, 4), round(y, 4), round(math.degrees(fwd), 2)],
                                   "objects": objs_rec}) + "\n")
            i += 1
            if i % 100 == 0:
                print(f"{i}/{a.n}  {time.time() - t0:.0f} s  layouts {layout_no}", flush=True)
    meta.close()
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {k}: {n}\n" for k, n in enumerate(NAMES)))
    print(f"{i} frames, {layout_no} layouts -> {out}\nboxes per class: {json.dumps(counts)}\ndropped: {dropped}")
    sim.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "yolo_sim"))
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--per-layout", type=int, default=20)
    ap.add_argument("--aim", type=float, default=0.65, help="fraction of poses aimed at an object")
    ap.add_argument("--home-frac", type=float, default=0.1, help="fraction of frames with the arm in home pose")
    ap.add_argument("--min-px", type=int, default=12, help="fewer visible pixels: object dropped")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
