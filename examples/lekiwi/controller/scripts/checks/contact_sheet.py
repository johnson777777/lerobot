#!/usr/bin/env python
"""FREE. One image of all saved frames with their ground-truth boxes (and optionally a detector's).

    python scripts/checks/contact_sheet.py                       # -> outputs/frames/contact_front.jpg
    python scripts/checks/contact_sheet.py --det outputs/det/owlv2.json --thr 0.3

Green: ground truth (label); magenta: detections at or above --thr. Simulation frames only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=str(ROOT / "outputs" / "frames"))
    ap.add_argument("--camera", default="front")
    ap.add_argument("--det", default=None)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--width", type=int, default=400, help="tile width in pixels")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    frames = Path(a.frames)
    names = json.loads((frames / "index.json").read_text())["frames"]
    det = json.loads(Path(a.det).read_text())["frames"] if a.det else {}
    tiles = []
    for n in names:
        img = cv2.imread(str(frames / f"{n}_{a.camera}.jpg"))
        h, w = img.shape[:2]
        s = a.width / w
        img = cv2.resize(img, (a.width, round(h * s)))
        th, tw = img.shape[:2]
        if a.camera == "front":
            for o in json.loads((frames / f"{n}.json").read_text())["objects"]:
                if not o["box"]:
                    continue
                b = o["box"]
                p0, p1 = (round(b[0] * tw), round(b[1] * th)), (round(b[2] * tw), round(b[3] * th))
                cv2.rectangle(img, p0, p1, (60, 220, 60), 1)
                cv2.putText(img, f"{o['label']} {o['distance_m']:.2f}m", (p0[0], max(10, p0[1] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 220, 60), 1, cv2.LINE_AA)
            for d in det.get(n, {}).get("dets", []):
                if d["conf"] < a.thr:
                    continue
                b = d["box"]
                p0, p1 = (round(b[0] * tw), round(b[1] * th)), (round(b[2] * tw), round(b[3] * th))
                cv2.rectangle(img, p0, p1, (180, 30, 230), 1)
                cv2.putText(img, f"{d['label']} {d['conf']:.2f}", (p0[0], min(th - 3, p1[1] + 11)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 30, 230), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (tw, 18), (20, 20, 20), -1)
        cv2.putText(img, n, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    th, tw = tiles[0].shape[:2]
    while len(tiles) % a.cols:
        tiles.append(np.zeros((th, tw, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
    out = Path(a.out) if a.out else frames / f"contact_{a.camera}{'_' + Path(a.det).stem if a.det else ''}.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(out)


if __name__ == "__main__":
    main()
