#!/usr/bin/env python
"""FREE (local GPU). Score YOLO weights on a YOLO-format split (e.g. the REAL test split of lekiwi-all).

Runs where the GPU is (lab server / Jetson Thor), needs ultralytics + torch.

    python real_eval.py --data real_yolo/data.yaml --split test --weights a.pt b.pt --out eval.json

Per weights: mAP50 per class (ultralytics val, conf 0.001), and with our own IoU >= 0.5 greedy
matching at --conf (default 0.25): precision / recall per class and overall, false positives per
frame (a detection is a FP if it matches no unmatched label of the same class), median ms/frame
(one predict() call, batch 1, after warm-up).

The real test labels are auto-labels checked by a model (Claude), not by a human: report these
numbers as "against model-checked labels".
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_labels(p: Path) -> list[tuple[int, list[float]]]:
    out = []
    for line in p.read_text().splitlines() if p.exists() else []:
        c, x, y, w, h = line.split()[:5]
        x, y, w, h = float(x), float(y), float(w), float(h)
        out.append((int(c), [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import yaml  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    cfg = yaml.safe_load(Path(a.data).read_text())
    names = cfg["names"]
    img_dir = Path(cfg[a.split])
    lab_dir = Path(str(img_dir).replace("/images/", "/labels/"))
    imgs = sorted(img_dir.glob("*.jpg"))
    res = {}
    for wpath in a.weights:
        m = YOLO(wpath)
        v = m.val(data=a.data, split=a.split, imgsz=a.imgsz, batch=16, conf=0.001, plots=False, verbose=False)
        map50 = {names[int(c)]: round(float(v.box.ap50[i]), 3) for i, c in enumerate(v.box.ap_class_index)}
        first = Image.open(imgs[0]).convert("RGB")
        for _ in range(5):
            m.predict(first, imgsz=a.imgsz, conf=a.conf, verbose=False)
        tp, fp, fn = {}, {}, {}
        ms = []
        for p in imgs:
            img = Image.open(p).convert("RGB")
            t = time.perf_counter()
            r = m.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            ms.append(1000 * (time.perf_counter() - t))
            w, h = img.size
            dets = sorted([(int(c), s, [b[0] / w, b[1] / h, b[2] / w, b[3] / h]) for b, s, c in
                           zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True)],
                          key=lambda d: -d[1])
            gts = read_labels(lab_dir / f"{p.stem}.txt")
            used = set()
            for c, _s, b in dets:
                best, bi = 0.5, None
                for j, (gc, gb) in enumerate(gts):
                    if j not in used and gc == c and iou(b, gb) >= best:
                        best, bi = iou(b, gb), j
                n = names[c]
                if bi is None:
                    fp[n] = fp.get(n, 0) + 1
                else:
                    used.add(bi)
                    tp[n] = tp.get(n, 0) + 1
            for j, (gc, _gb) in enumerate(gts):
                if j not in used:
                    fn[names[gc]] = fn.get(names[gc], 0) + 1
        per = {}
        for n in names.values():
            t_, f_, m_ = tp.get(n, 0), fp.get(n, 0), fn.get(n, 0)
            per[n] = {"gt": t_ + m_, "tp": t_, "fp": f_, "fn": m_,
                      "P": round(t_ / (t_ + f_), 3) if t_ + f_ else None,
                      "R": round(t_ / (t_ + m_), 3) if t_ + m_ else None, "mAP50": map50.get(n)}
        T, F, M = sum(tp.values()), sum(fp.values()), sum(fn.values())
        res[wpath] = {"frames": len(imgs), "mAP50": round(float(v.box.map50), 3), "conf": a.conf,
                      "P": round(T / (T + F), 3) if T + F else None, "R": round(T / (T + M), 3) if T + M else None,
                      "fp_per_frame": round(F / len(imgs), 3), "median_ms": round(statistics.median(ms), 2),
                      "per_class": per}
        print(f"{wpath}: mAP50 {res[wpath]['mAP50']} P {res[wpath]['P']} R {res[wpath]['R']} "
              f"FP/frame {res[wpath]['fp_per_frame']} {res[wpath]['median_ms']} ms")
        for n, d in per.items():
            print(f"   {n:22s} gt {d['gt']:4d} tp {d['tp']:4d} fp {d['fp']:4d} P {d['P']} R {d['R']} mAP50 {d['mAP50']}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
