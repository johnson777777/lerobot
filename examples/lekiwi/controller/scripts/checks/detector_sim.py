#!/usr/bin/env python
"""FREE. Score detector outputs (bench_detectors.py) against the sim ground truth (capture_sim_frames.py).

    python scripts/checks/detector_sim.py --frames outputs/frames --det outputs/det

Per model and confidence threshold: recall per label (a ground-truth box counts as found when a
detection with the same label overlaps it, IoU >= --iou, or its centre falls inside it, for tiny
screws), false positives per frame, and the bearing / distance error of found objects through
cap/geometry.py (the numbers detect_obs() would return). Ground-truth boxes ignore occlusion, so a
hidden object counts as missed: compare models with each other, not against 100 %.
Simulation frames only: says nothing about real images.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from lekiwi_control.cap.geometry import CameraGeometry, estimate  # noqa: E402


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def centre_in(d, g) -> bool:
    cu, cv = 0.5 * (d[0] + d[2]), 0.5 * (d[1] + d[3])
    return g[0] <= cu <= g[2] and g[1] <= cv <= g[3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=str(ROOT / "outputs" / "frames"))
    ap.add_argument("--det", default=str(ROOT / "outputs" / "det"))
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--xnms", type=float, default=0.0, help="cross-label suppression IoU (0: off)")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    a = ap.parse_args()
    frames, det = Path(a.frames), Path(a.det)
    idx = json.loads((frames / "index.json").read_text())
    g = idx["geometry"]
    geom = CameraGeometry(g["width"], g["height"], g["fx"], g["fy"], g["cx"], g["cy"], np.array(g["R"]), np.array(g["t"]))
    truth = {n: json.loads((frames / f"{n}.json").read_text())["objects"] for n in idx["frames"]}
    n_frames = len(truth)
    for f in sorted(det.glob("*.json")):
        rec = json.loads(f.read_text())
        print(f"\n== {f.stem}: {rec['model']}  (median {rec.get('median_ms')} ms/frame, load {rec.get('load_s')} s)")
        for thr in a.thr:
            found: dict[str, list[int]] = {}
            fp = 0
            located = 0   # ground-truth boxes hit by a detection of ANY label (localisation only)
            b_err, d_err = [], []
            for name, objs in truth.items():
                dets = [d for d in rec["frames"].get(name, {}).get("dets", []) if d["conf"] >= thr]
                if a.xnms:   # across labels: where boxes overlap, keep only the most confident label
                    keep: list[dict] = []
                    for d in sorted(dets, key=lambda d: -d["conf"]):
                        if all(iou(d["box"], k["box"]) < a.xnms for k in keep):
                            keep.append(d)
                    dets = keep
                used = set()
                for o in objs:
                    if not o["box"]:
                        continue
                    if any(iou(d["box"], o["box"]) >= a.iou or centre_in(d["box"], o["box"]) for d in dets):
                        located += 1
                    hit = None
                    for i, d in enumerate(dets):
                        if i in used or d["label"] != o["label"]:
                            continue
                        if iou(d["box"], o["box"]) >= a.iou or centre_in(d["box"], o["box"]):
                            hit = i
                            break
                    found.setdefault(o["label"], [0, 0])
                    found[o["label"]][1] += 1
                    if hit is None:
                        continue
                    used.add(hit)
                    found[o["label"]][0] += 1
                    e = estimate(tuple(dets[hit]["box"]), geom, (o["size_wdh_m"][1], o["size_wdh_m"][0]))
                    if e.distance_m is not None and not o.get("box_cut"):
                        b_err.append(abs(e.bearing_deg - o["bearing_deg"]))
                        d_err.append(abs(e.distance_m - o["distance_m"]))
                fp += len(dets) - len(used)
            tot = sum(v[1] for v in found.values())
            hit = sum(v[0] for v in found.values())
            per = ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(found.items()))
            med = (lambda xs: f"{statistics.median(xs):.3f}" if xs else "-")
            print(f"  thr {thr:.2f}: recall {hit}/{tot} (any label: {located})  false pos/frame {fp / n_frames:.1f}  "
                  f"|bearing err| med {med(b_err)} deg  |dist err| med {med(d_err)} m (max "
                  f"{max(d_err) if d_err else 0:.3f})\n      {per}")


if __name__ == "__main__":
    main()
