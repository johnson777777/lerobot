#!/usr/bin/env python
"""FREE (local GPU). Run a fine-tuned ultralytics YOLO on saved frames; write boxes in the bench format.

Runs where the GPU is (lab server / Jetson Thor), NOT in the controller's environment (needs
ultralytics + torch). Same output as bench_detectors.py, scored by detector_sim.py:

    python yolo_predict.py --weights best.pt --frames outputs/frames --out outputs/det/yolo_sim_small.json
    python scripts/checks/detector_sim.py --frames outputs/frames --det outputs/det [--xnms 0.5]

Training set: yolo_sim_dataset.py (simulation renders). Training (ultralytics CLI), e.g.:
    yolo detect train data=yolo_sim/data.yaml model=yolo11s.pt imgsz=640 epochs=80 patience=20 batch=32

Output: {"model", "load_s", "median_ms", "frames": {name: {"ms", "dets": [{"label", "conf",
"box": [u0, v0, u1, v1] normalised}]}}}. `ms` is one predict() call per frame (pre + inference +
NMS, batch 1) after --warmup calls. Simulation frames only: says nothing about real images.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", required=True, help="dir with index.json and <name>_front.jpg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--half", action="store_true", help="FP16 inference")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--name", default=None, help="model name in the JSON (default: weights path)")
    a = ap.parse_args()

    from PIL import Image  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    frames = Path(a.frames)
    names = json.loads((frames / "index.json").read_text())["frames"]
    t = time.perf_counter()
    m = YOLO(a.weights)
    load = time.perf_counter() - t
    images = {n: Image.open(frames / f"{n}_front.jpg").convert("RGB") for n in names}
    first = images[names[0]]
    for _ in range(a.warmup):
        m.predict(first, imgsz=a.imgsz, conf=a.conf, half=a.half, verbose=False)
    out: dict[str, dict] = {}
    for n, img in images.items():
        t = time.perf_counter()
        r = m.predict(img, imgsz=a.imgsz, conf=a.conf, half=a.half, verbose=False)[0]
        ms = 1000 * (time.perf_counter() - t)
        w, h = img.size
        dets = [{"label": r.names[int(c)], "conf": round(float(s), 3),
                 "box": [round(float(b[0]) / w, 4), round(float(b[1]) / h, 4), round(float(b[2]) / w, 4),
                         round(float(b[3]) / h, 4)]}
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True)]
        out[n] = {"ms": round(ms, 2), "dets": dets}
    med = statistics.median(v["ms"] for v in out.values())
    rec = {"model": a.name or a.weights, "imgsz": a.imgsz, "half": a.half, "load_s": round(load, 2),
           "median_ms": round(med, 2), "frames": out}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"{len(out)} frames, median {med:.1f} ms/frame -> {a.out}")


if __name__ == "__main__":
    main()
