"""Draw the alignment detector's boxes on recorded videos (run_mission.py --video ... --camera overview,front,wrist).

Every frame of the front and wrist videos goes through the same detector and prompts as navigation/align.py (OWLv2,
the category labels of configs/categories.yaml), boxes with label and score. On the wrist view also: the region
ignored as the gripper (`wrist_mask_u_min`) and the pick target points of script.align (where the item sits at the
start of the real demos). Output: one mp4, overview | front | wrist.

python scripts/overlay_detections.py logs/align_full   # reads logs/align_full_{overview,front,wrist}.mp4
Real robot (no overview camera): run_mission.py --env real ... --video logs/run.mp4 --camera front,wrist, then
python scripts/overlay_detections.py logs/run
The videos are read as BGR mp4s (as both writers store them).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lekiwi_control.core.align_config import AlignConfig  # noqa: E402
from lekiwi_control.perception.detections import CategoryMap  # noqa: E402
from lekiwi_control.perception.owl_detector import make_owl_detector  # noqa: E402

COLOURS = {"screws": (0, 200, 255), "tools": (255, 120, 0), "markers": (255, 0, 255)}  # BGR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", help="video path without _<camera>.mp4")
    ap.add_argument("--out", help="default <stem>_detections.mp4")
    ap.add_argument("--min-score", type=float, default=0.1)
    args = ap.parse_args()
    import cv2  # noqa: PLC0415

    cfg = AlignConfig()
    cats = CategoryMap.load(ROOT / "configs/categories.yaml")
    det = make_owl_detector(cats.label_vocabulary(), **cfg.detector_args)
    item_prompts = list(dict.fromkeys([p for c in cats.categories.values() for p in c]
                                      + [p for t in cfg.targets.values() for p in t.prompts]))
    home_prompts = [lbl for h in cats.homes.values() for lbl in h.labels]
    cams = [c for c in ("overview", "front", "wrist") if Path(f"{args.stem}_{c}.mp4").exists()]  # real: no overview
    if not {"front", "wrist"} <= set(cams):
        raise SystemExit(f"need {args.stem}_front.mp4 and {args.stem}_wrist.mp4")
    caps = {c: cv2.VideoCapture(f"{args.stem}_{c}.mp4") for c in cams}
    fps = caps["front"].get(cv2.CAP_PROP_FPS) or 10.0
    out = None
    n = 0
    while True:
        frames = {}
        for c, cap in caps.items():
            ok, f = cap.read()
            if not ok:
                frames = {}
                break
            frames[c] = cv2.resize(f, (640, 480))
        if not frames:
            break
        for cam, prompts in (("front", item_prompts + home_prompts), ("wrist", item_prompts)):
            img = frames[cam]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if cam == "wrist":
                x = int(cfg.wrist_mask_u_min * 640)
                shade = img.copy()
                shade[:, x:] = (shade[:, x:] * 0.5).astype(np.uint8)
                img[:] = shade
                for key, t in cfg.targets.items():
                    if t.camera == "wrist":
                        cat = key.split("/")[1]
                        cv2.drawMarker(img, (int(t.u * 640), int(t.v * 480)), COLOURS[cat], cv2.MARKER_CROSS, 18, 2)
                        cv2.putText(img, f"target {cat}", (int(t.u * 640) + 8, int(t.v * 480) - 6), 0, 0.4,
                                    COLOURS[cat], 1)
            for d in det.detect(rgb, prompts):
                if d["score"] < args.min_score:
                    continue
                u0, v0, u1, v1 = d["box"]
                if cam == "wrist" and (u0 + u1) / 2 > cfg.wrist_mask_u_min:
                    continue
                kind, cat = cats.classify(d["label"])
                col = (0, 255, 0) if kind == "home" else COLOURS.get(cat, (255, 255, 255))
                p0, p1 = (int(u0 * 640), int(v0 * 480)), (int(u1 * 640), int(v1 * 480))
                cv2.rectangle(img, p0, p1, col, 2)
                cv2.putText(img, f"{d['label']} {d['score']:.2f}", (p0[0], max(12, p0[1] - 4)), 0, 0.45, col, 1)
        for c, f in frames.items():
            cv2.putText(f, c, (8, 22), 0, 0.7, (0, 255, 255), 2)
        img = np.hstack([frames[c] for c in cams])
        cv2.putText(img, f"OWLv2 (google/owlv2-base-patch16-ensemble), boxes with score >= {args.min_score:.2f}",
                    (640 * cams.index("front") + 10, 470), 0, 0.45, (255, 255, 255), 1)
        if out is None:
            out = cv2.VideoWriter(args.out or f"{args.stem}_detections.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                  (img.shape[1], img.shape[0]))
        out.write(img)
        n += 1
    if out is not None:
        out.release()
    print(f"{n} frames -> {args.out or f'{args.stem}_detections.mp4'}")


if __name__ == "__main__":
    main()
