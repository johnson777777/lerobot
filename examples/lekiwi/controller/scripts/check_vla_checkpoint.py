#!/usr/bin/env python3
"""Check the SmolVLA checkpoint of `script.smolvla` before a contest run. NO ROBOT CONNECTION.

    python scripts/check_vla_checkpoint.py                 # read the saved configs only (no model, no GPU)
    python scripts/check_vla_checkpoint.py --load          # also load SmolVLA on the GPU and time inference
    python scripts/check_vla_checkpoint.py --subfolder checkpoint-035000 --path Maxwell-HSU/lekiwi-final-smolvla-simreal

Without --load: prints what the controller will feed the checkpoint (state keys, cameras, the camera
rename of the saved preprocessor) and the action size, and flags mismatches.
With --load: loads the policy (GPU memory!) and runs 3 inferences on blank camera images and a zero arm
state, printing the time per chunk and the arm action ranges. Nothing is sent anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.skills.smolvla import ARM_KEYS, STATE_NAMES, SmolVlaProvider, resolve_checkpoint  # noqa: E402


def static_check(ckpt: Path) -> int:
    problems = 0
    cfg = json.loads((ckpt / "config.json").read_text())
    feats = {k: v.get("shape") for k, v in cfg.get("input_features", {}).items()}
    out = {k: v.get("shape") for k, v in cfg.get("output_features", {}).items()}
    print(f"checkpoint:   {ckpt}")
    print(f"policy type:  {cfg.get('type')}  device {cfg.get('device')}  n_action_steps {cfg.get('n_action_steps')}")
    n_cfg = (feats.get("observation.state") or [None])[0]
    n_stats = None
    for f in ckpt.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"):
        from safetensors.numpy import load_file  # noqa: PLC0415

        mean = load_file(str(f)).get("observation.state.mean")
        n_stats = None if mean is None else int(mean.shape[-1])
    print(f"state in:     config.json {n_cfg}, normalizer stats {n_stats}; controller sends {len(STATE_NAMES)} "
          f"(6 arm joints + 3 base velocities, as lerobot-rollout)")
    if n_stats is not None and n_stats != len(STATE_NAMES):
        print(f"  PROBLEM: the normalizer expects {n_stats} state values (it does not slice)")
        problems += 1
    n_act = (out.get("action") or [0])[0]
    print(f"action out:   {n_act} (controller uses the first 6 = {list(ARM_KEYS)}; base forced to 0)")
    if n_act < len(ARM_KEYS):
        print("  PROBLEM: fewer than 6 actions")
        problems += 1
    pre = json.loads((ckpt / "policy_preprocessor.json").read_text())
    rename = next((s.get("config", {}).get("rename_map") for s in pre.get("steps", [])
                   if "rename" in str(s.get("registry_name"))), None)
    print(f"rename:       {rename or 'none in the saved preprocessor'}")
    cams = [k for k in feats if k.startswith("observation.images.")]
    fed = {f"observation.images.{c}" for c in ("front", "wrist")}
    fed = {(rename or {}).get(k, k) for k in fed}
    print(f"cameras:      model {cams}; controller feeds {sorted(fed)}")
    unknown = fed - set(cams)
    if unknown:
        print(f"  PROBLEM: {sorted(unknown)} not inputs of the model (rename missing?)")
        problems += 1
    extra = set(cams) - fed
    if extra:
        print(f"  note: model inputs not fed: {sorted(extra)} (same as lerobot-rollout with front + wrist)")
    return problems


def load_check(scfg, ckpt: str) -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    obs = dict.fromkeys(STATE_NAMES, 0.0)
    obs["front"] = np.zeros((480, 640, 3), dtype=np.uint8)
    obs["wrist"] = np.zeros((480, 640, 3), dtype=np.uint8)
    scfg = scfg.model_copy(update={"path": ckpt, "subfolder": None})
    prov = SmolVlaProvider(scfg, lambda: obs)
    t0 = time.monotonic()
    prov.ensure_loaded()
    print(f"loaded in {time.monotonic() - t0:.1f} s")
    run = prov.make("pick", "Pick up the screw", {})
    for i in range(3):
        t0 = time.monotonic()
        chunk = run._infer()
        print(f"inference {i + 1}: {time.monotonic() - t0:.2f} s, chunk {tuple(chunk.shape)}")
    lo, hi = chunk[:, :6].min(axis=0), chunk[:, :6].max(axis=0)
    for j, k in enumerate(ARM_KEYS):
        print(f"  {k:24s} {lo[j]:+8.2f} .. {hi[j]:+8.2f}")
    if torch.cuda.is_available():
        print(f"GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB peak")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--path", help="override script.smolvla.path")
    ap.add_argument("--subfolder", help="override script.smolvla.subfolder")
    ap.add_argument("--load", action="store_true", help="load the model on the GPU and time inference")
    a = ap.parse_args()
    scfg = load_config(a.config).script.smolvla
    upd = {k: v for k, v in (("path", a.path), ("subfolder", a.subfolder)) if v}
    scfg = scfg.model_copy(update=upd)
    ckpt = Path(resolve_checkpoint(scfg))
    problems = static_check(ckpt)
    if a.load:
        load_check(scfg, str(ckpt))
    print("OK" if not problems else f"{problems} PROBLEM(S)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
