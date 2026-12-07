#!/usr/bin/env python
"""FREE (local GPU). Run open-vocabulary detectors on saved frames; write their boxes as JSON.

Runs where the GPU is (lab server / Jetson Thor), NOT in the controller's environment: needs torch,
ultralytics (YOLO-World) and transformers (OWLv2, Grounding DINO). Weights download to HF_HOME /
the ultralytics dir on first use.

    python bench_detectors.py --frames outputs/frames --out outputs/det --models yolo_world owlv2 gdino

Prompts = the labels in the frames' ground-truth JSONs (from capture_sim_frames.py). Output per
model: <out>/<model>.json = {"model", "load_s", "frames": {name: {"ms": float, "dets": [
{"label", "conf", "box": [u0, v0, u1, v1] normalised}]}}}. Scoring: detector_sim.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULTS = {
    "yolo_world": "yolov8l-worldv2.pt",
    "owlv2": "google/owlv2-base-patch16-ensemble",
    "gdino": "IDEA-Research/grounding-dino-base",
}


def labels_of(frames: Path) -> tuple[list[str], list[str]]:
    names = json.loads((frames / "index.json").read_text())["frames"]
    labels: set[str] = set()
    for n in names:
        labels |= {o["label"] for o in json.loads((frames / f"{n}.json").read_text())["objects"]}
    return names, sorted(labels)


def run_yolo_world(weights: str, images: list, labels: list[str], thr: float):
    from ultralytics import YOLOWorld  # noqa: PLC0415

    t = time.perf_counter()
    m = YOLOWorld(weights)
    m.set_classes(labels)
    load = time.perf_counter() - t
    out = []
    for img in images:
        t = time.perf_counter()
        r = m.predict(img, conf=thr, verbose=False)[0]
        ms = 1000 * (time.perf_counter() - t)
        w, h = img.size
        dets = [{"label": labels[int(c)], "conf": round(float(s), 3),
                 "box": [round(float(b[0]) / w, 4), round(float(b[1]) / h, 4), round(float(b[2]) / w, 4), round(float(b[3]) / h, 4)]}
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True)]
        out.append((ms, dets))
    return load, out


def run_hf(kind: str, model_id: str, images: list, labels: list[str], thr: float):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: PLC0415

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = time.perf_counter()
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(dev).eval()
    load = time.perf_counter() - t
    out = []
    for img in images:
        w, h = img.size
        t = time.perf_counter()
        with torch.no_grad():
            if kind == "owlv2":
                inp = proc(text=[[f"a photo of a {l}" for l in labels]], images=img, return_tensors="pt").to(dev)
                res = model(**inp)
                # OWLv2 pads the image to a square: boxes are relative to the padded side
                side = max(w, h)
                pp = getattr(proc, "post_process_object_detection", None) or proc.post_process_grounded_object_detection
                post = pp(outputs=res, threshold=thr, target_sizes=torch.tensor([[side, side]]).to(dev))[0]  # transformers 4 / 5
                names = [labels[int(i)] for i in post["labels"]]
            else:
                # one pass per label: with all labels in one prompt, Grounding DINO merges neighbouring
                # phrases into labels like "blue box green box white bin"
                boxes, scores, names = [], [], []
                for lab in labels:
                    inp = proc(images=img, text=f"{lab}.", return_tensors="pt").to(dev)
                    res = model(**inp)
                    p = proc.post_process_grounded_object_detection(
                        res, inp.input_ids, threshold=thr, text_threshold=thr, target_sizes=[(h, w)])[0]
                    boxes += p["boxes"].tolist()
                    scores += p["scores"].tolist()
                    names += [lab] * len(p["scores"])
                post = {"boxes": torch.tensor(boxes).reshape(-1, 4), "scores": torch.tensor(scores)}
        if dev == "cuda":
            torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t)
        dets = []
        for b, s, n in zip(post["boxes"].tolist(), post["scores"].tolist(), names, strict=True):
            dets.append({"label": n, "conf": round(float(s), 3),
                         "box": [round(max(0.0, b[0]) / w, 4), round(max(0.0, b[1]) / h, 4),
                                 round(min(w, b[2]) / w, 4), round(min(h, b[3]) / h, 4)]})
        out.append((ms, dets))
    return load, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(DEFAULTS))
    ap.add_argument("--camera", default="front")
    ap.add_argument("--thr", type=float, default=0.1, help="low on purpose: detector_sim.py sweeps thresholds")
    a = ap.parse_args()
    from PIL import Image  # noqa: PLC0415

    frames, out = Path(a.frames), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, labels = labels_of(frames)
    images = [Image.open(frames / f"{n}_{a.camera}.jpg").convert("RGB") for n in names]
    print(f"{len(images)} frames, prompts: {labels}")
    for key in a.models:
        mid = DEFAULTS[key]
        if key == "yolo_world":
            load, res = run_yolo_world(mid, images, labels, a.thr)
        else:
            load, res = run_hf(key, mid, images, labels, a.thr)
        # first frame includes warm-up: report the median of the rest
        ms = sorted(r[0] for r in res[1:]) or [res[0][0]]
        rec = {"model": mid, "camera": a.camera, "load_s": round(load, 1), "thr": a.thr,
               "median_ms": round(ms[len(ms) // 2], 1),
               "frames": {n: {"ms": round(r[0], 1), "dets": r[1]} for n, r in zip(names, res, strict=True)}}
        (out / f"{key}.json").write_text(json.dumps(rec, indent=1))
        print(f"{key:11s} {mid}: load {load:.1f} s, median {rec['median_ms']} ms/frame, "
              f"{sum(len(r[1]) for r in res)} boxes")


if __name__ == "__main__":
    main()
