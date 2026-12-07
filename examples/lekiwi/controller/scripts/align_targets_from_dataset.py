"""Where the VLA expects the object at its start, from the real demonstrations.

For every episode of the LeRobot set (default jjjff/lekiwi-all), the first frame is the robot as the VLA starts: arm
at home, base stopped beside the object (pick) or the container (place). The detector is run on the camera that sees
it there: the WRIST camera for picks (at home it looks at the floor in front of the gripper; the front camera no
longer sees an object that close) and the FRONT camera for places. The box of the category (highest score) is kept;
per category the median box centre and size and their spread are written as the alignment targets of
navigation/align.py, plus a contact sheet to check the boxes by eye.

python scripts/align_targets_from_dataset.py --out configs/align_targets.yaml --sheet logs/align_targets.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lekiwi_control.perception.detections import CategoryMap  # noqa: E402
from lekiwi_control.perception.owl_detector import make_owl_detector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="jjjff/lekiwi-all")
    ap.add_argument("--categories", default=str(ROOT / "configs/categories.yaml"))
    ap.add_argument("--out", default=str(ROOT / "configs/align_targets.yaml"))
    ap.add_argument("--sheet", default=str(ROOT / "logs/align_targets.jpg"))
    ap.add_argument("--min-score", type=float, default=0.05)
    args = ap.parse_args()

    import cv2  # noqa: PLC0415

    from lerobot.datasets import LeRobotDataset  # noqa: PLC0415

    cats = CategoryMap.load(Path(args.categories))
    task_of = {}
    for c, labels in cats.categories.items():
        task_of[cats.instruction("pick", c)] = ("pick", c, "wrist", labels)
        home = next(h for h, hc in cats.homes.items() if hc.category == c)
        task_of[cats.instruction("place", c)] = ("place", c, "front", cats.homes[home].labels)
    det = make_owl_detector(cats.label_vocabulary(), min_score=args.min_score)
    ds = LeRobotDataset(args.repo)
    rows, tiles = [], []
    for e in ds.meta.episodes:
        start = int(e["dataset_from_index"])
        item = ds[start]
        task = item["task"]
        if task not in task_of:
            continue
        action, cat, cam, prompts = task_of[task]
        img = (item[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        found = det.detect(img, list(prompts))
        best = found[0] if found else None
        row = {"episode": int(e["episode_index"]), "action": action, "category": cat, "camera": cam,
               "box": best and [round(v, 4) for v in best["box"]], "score": best and round(best["score"], 3),
               "label": best and best["label"]}
        rows.append(row)
        print(row, flush=True)
        t = cv2.resize(img, (240, 180))
        if best:
            u0, v0, u1, v1 = best["box"]
            cv2.rectangle(t, (int(u0 * 240), int(v0 * 180)), (int(u1 * 240), int(v1 * 180)), (255, 0, 255), 2)
        cv2.putText(t, f"{row['episode']} {action} {cat}", (3, 172), 0, 0.4, (255, 255, 0), 1)
        tiles.append(t)
    targets: dict = {"source": args.repo, "detector": "owlv2 (perception/owl_detector.py)", "targets": {}}
    for action in ("pick", "place"):
        for cat in cats.categories:
            rs = [r for r in rows if r["action"] == action and r["category"] == cat]
            ok = np.array([r["box"] for r in rs if r["box"]], float)
            if not len(ok):
                continue
            cu, cv = (ok[:, 0] + ok[:, 2]) / 2, (ok[:, 1] + ok[:, 3]) / 2
            targets["targets"][f"{action}/{cat}"] = {
                "camera": rs[0]["camera"],
                "u": round(float(np.median(cu)), 4), "v": round(float(np.median(cv)), 4),
                "u_iqr": [round(float(q), 4) for q in np.percentile(cu, [25, 75])],
                "v_iqr": [round(float(q), 4) for q in np.percentile(cv, [25, 75])],
                "width": round(float(np.median(ok[:, 2] - ok[:, 0])), 4),
                "height": round(float(np.median(ok[:, 3] - ok[:, 1])), 4),
                "episodes": len(rs), "detected": len(ok),
            }
    targets["episodes"] = rows
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(yaml.safe_dump(targets, sort_keys=False))
    if tiles:
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        Path(args.sheet).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.sheet, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(yaml.safe_dump(targets["targets"], sort_keys=False))


if __name__ == "__main__":
    main()
