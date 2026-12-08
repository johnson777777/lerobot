"""YOLO detections drawn on a run_servo.py recording (or any front/wrist mp4 pair), frame by frame.

python scripts/overlay_servo.py logs/servo/<stamp>/video   # reads video_front.mp4 + video_wrist.mp4
-> video_detections.mp4: front | wrist, every YOLO box (and the colour fallback boxes) as the mission sees them,
the gripper side of the wrist view dimmed, the front floor line. The mp4s are read as BGR (as the recorder writes them).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lekiwi_control.servo.config import load_servo_config  # noqa: E402
from lekiwi_control.servo.vision import annotate, colour_boxes, typed  # noqa: E402
from lekiwi_control.servo.yolo import YoloDetector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", help="video path without _front.mp4 / _wrist.mp4")
    ap.add_argument("--servo", default=str(ROOT / "configs" / "servo.yaml"))
    ap.add_argument("--out", help="default <stem>_detections.mp4")
    args = ap.parse_args()
    import cv2  # noqa: PLC0415

    cfg = load_servo_config(args.servo)
    det = YoloDetector(cfg.yolo)
    caps = {c: cv2.VideoCapture(f"{args.stem}_{c}.mp4") for c in ("front", "wrist")}
    if not all(c.isOpened() for c in caps.values()):
        raise SystemExit(f"need {args.stem}_front.mp4 and {args.stem}_wrist.mp4")
    fps = caps["front"].get(cv2.CAP_PROP_FPS) or 10.0
    out_path = args.out or f"{args.stem}_detections.mp4"
    out, n = None, 0
    while True:
        imgs = {}
        for c, cap in caps.items():
            ok, f = cap.read()
            if not ok:
                break
            imgs[c] = cv2.cvtColor(cv2.resize(f, (640, 480)), cv2.COLOR_BGR2RGB)
        if len(imgs) < 2:
            break
        raw = det.detect_many([imgs["front"], imgs["wrist"]])
        front = typed(raw[0], "front", cfg)
        front += colour_boxes(imgs["front"], "front", cfg, {d.label for d in front if d.kind == "container"})
        img = annotate(imgs, front + typed(raw[1], "wrist", cfg), f"frame {n}  YOLO {cfg.yolo.repo} conf "
                       f">= {cfg.yolo.conf} (+ colour fallback boxes, score 0.50)", cfg)
        if out is None:
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        out.write(img)
        n += 1
    if out is not None:
        out.release()
    print(f"{n} frames -> {out_path}")


if __name__ == "__main__":
    main()
