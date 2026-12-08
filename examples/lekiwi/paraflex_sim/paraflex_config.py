"""Configs and unit conventions of the LeKiwi + ParaFlex MuJoCo port.

The YAML files in configs/ are copies of lekiwi_paraflex_newenv/configs/new_env (the Isaac Sim project); load_config()
merges their `base:` chains exactly as the Isaac task does (leisaac/tasks/lekiwi_new_env/config.py). Keys about USD
files or PhysX are read by nobody here.

Angles: the sim joints use the angles of the Isaac robot (lekiwi.usd); real datasets and models use the angles of the
real arm calibration. The offset sets are copied from tools/new_env/real_sim.py (dataset = sim + offset); set C belongs
to the ParaFlex robot and its dataset jjjff/paraflex-seperate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "configs"
ASSETS = HERE / "assets"

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# real_sim.py of the Isaac project, 2026-12-05 (all values provisional there; C is the one for the ParaFlex set)
OFFSET_SETS = {
    "B": {
        "shoulder_pan": -9.011,
        "shoulder_lift": 10.198,
        "elbow_flex": 0.0,
        "wrist_flex": 0.0,
        "wrist_roll": 0.0,
    },
    "D": {
        "shoulder_pan": -9.011,
        "shoulder_lift": 10.198,
        "elbow_flex": 4.791,
        "wrist_flex": 4.132,
        "wrist_roll": 0.0,
    },
    "P": {
        "shoulder_pan": -9.011,
        "shoulder_lift": 5.0,
        "elbow_flex": 0.0,
        "wrist_flex": 0.0,
        "wrist_roll": 0.0,
    },
    "C": {
        "shoulder_pan": -8.835,
        "shoulder_lift": 5.583,
        "elbow_flex": 0.396,
        "wrist_flex": -0.264,
        "wrist_roll": -7.209,
    },
    # Isaac real2sim calibration 2026-12-07 (brev ~/claude/real2sim/calib/CALIBRATION.md): replays the real data best;
    # lekiwi-comp shares the calibration (same wrist-view jaw at equal readings, same floor-grasp height)
    "H": {
        "shoulder_pan": -8.835,
        "shoulder_lift": 1.863,
        "elbow_flex": 5.187,
        "wrist_flex": 3.868,
        "wrist_roll": -7.209,
    },
}
# opening of one jaw (m) at gripper 0 % and 100 % (robot json jaw_opening_m; the ParaFlex source model)
JAW_OPENING_M = (-0.0017, 0.025)
# names of the LeKiwi client features, in the order of the 9-D state and action of the datasets
STATE_NAMES = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
    "x.vel",
    "y.vel",
    "theta.vel",
)


def load_config(path: str | Path) -> dict:
    """yaml -> dict. A file with `base: other.yaml` (path relative to the file) holds only the keys that differ.
    `base` can be a list: the files are merged in order, a later file wins. A key set to null (~) in a later file
    removes that key of an earlier file. (Same rules as the Isaac task.)"""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path
    raw = yaml.safe_load(path.read_text())
    if "base" not in raw:
        return raw

    def merge(a, b):
        for k, v in b.items():
            a[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return a

    bases, out = raw.pop("base"), {}
    for b in [bases] if isinstance(bases, str) else bases:
        out = merge(out, load_config(path.parent / b))

    def drop_null(d):
        return {k: drop_null(v) if isinstance(v, dict) else v for k, v in d.items() if v is not None}

    return drop_null(merge(out, raw))


def offsets_deg(offset_set: str = "C") -> np.ndarray:
    return np.array([OFFSET_SETS[offset_set][j] for j in ARM])


def dataset_to_sim_deg(deg, offset_set: str = "C") -> np.ndarray:
    return np.asarray(deg, dtype=float) - offsets_deg(offset_set)


def sim_to_dataset_deg(deg, offset_set: str = "C") -> np.ndarray:
    return np.asarray(deg, dtype=float) + offsets_deg(offset_set)


def gripper_pct_to_opening(pct) -> np.ndarray:
    lo, hi = JAW_OPENING_M
    return lo + np.asarray(pct, dtype=float) / 100.0 * (hi - lo)


def opening_to_gripper_pct(opening) -> np.ndarray:
    lo, hi = JAW_OPENING_M
    return (np.asarray(opening, dtype=float) - lo) / (hi - lo) * 100.0


def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
