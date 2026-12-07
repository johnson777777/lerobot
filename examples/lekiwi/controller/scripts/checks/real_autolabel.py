#!/usr/bin/env python
"""Auto-label real LeKiwi frames (from real_frames_extract.py) for the 9-class YOLO detector.

Stages (labels are proposals checked by a model, NOT human ground truth):

  propose  FREE (GPU server). Sim YOLO (--weights) + Grounding DINO, one label per pass (the 9 class
           prompts + "robot gripper", batched as 10 copies of the image), on every frame.
           -> <work>/proposals.jsonl
  merge    FREE. Fuse proposals into labels using class agreement, colour cues and the episode's task
           as a prior; boxes that stay ambiguous are listed in <work>/uncertain.jsonl.
           -> <work>/labels.jsonl  ({"name", "boxes": [{"label", "box": [u0,v0,u1,v1], "src", "q"}]})
  vlm      PAID (OpenRouter, Gemini; LOCAL machine with configs/local.yaml). Asks vlm_detect() on the
           frames listed in uncertain.jsonl (at most --max-calls, needs --yes) and writes
           <work>/vlm.jsonl; `merge --vlm` then uses Gemini's labels for those frames.
  sheet    FREE. Contact sheets with the labels drawn, for visual review.
  edit     FREE. Apply hand corrections from a JSON file {name: [{"label", "box"}] | {"drop": [i..],
           "relabel": {i: label}, "add": [...]}} to labels.jsonl (-> labels_fixed.jsonl).
  export   FREE. Write a YOLO dataset (images/{train,val,test}, labels/..., data.yaml) using the
           split column of the frame index; optionally list a sim YOLO train dir to mix in.

Run Python on downloaded data with `-I`; the dataset is untrusted data, nothing from it is run.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

CLASSES = ["blue box", "blue marker", "box cutter", "green box", "phillips screwdriver", "red marker",
           "screw", "slotted screwdriver", "white bin"]
CONTAINERS = {"blue box", "green box", "white bin"}
TOOLS = {"phillips screwdriver", "slotted screwdriver", "box cutter"}
MARKERS = {"blue marker", "red marker"}
GRIPPER = "robot gripper"


def read_jsonl(p: Path) -> list[dict]:
    """Rows of a JSONL file; a truncated last line (crash while writing) is skipped."""
    rows = []
    for x in p.read_text().splitlines() if p.exists() else []:
        try:
            rows.append(json.loads(x))
        except json.JSONDecodeError:
            print(f"skipping a bad line in {p}", file=sys.stderr)
    return rows


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inside(a, b) -> float:
    """Fraction of box a inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


# ---------------------------------------------------------------- propose
def propose(a) -> None:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    frames, work = Path(a.frames), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    index = read_jsonl(frames / f"index_{a.camera}.jsonl")
    out_p = work / (f"proposals.s{a.shard[0]}.jsonl" if a.shard else "proposals.jsonl")
    if a.shard:
        index = [r for i, r in enumerate(index) if i % a.shard[1] == a.shard[0]]
    old = read_jsonl(out_p)
    done = {r["name"] for r in old}
    write_jsonl(out_p, old)   # drop a truncated last line before appending
    yolo = YOLO(a.weights)
    proc = AutoProcessor.from_pretrained(a.gdino)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(a.gdino).to("cuda").eval()
    prompts = CLASSES + [GRIPPER]
    t = time.perf_counter()
    with out_p.open("a") as f:
        for i, row in enumerate(index):
            if row["name"] in done:
                continue
            img = Image.open(frames / a.camera / f"{row['name']}.jpg").convert("RGB")
            w, h = img.size
            r = yolo.predict(img, imgsz=640, conf=0.05, verbose=False)[0]
            ydets = [{"label": r.names[int(c)], "conf": round(float(s), 3),
                      "box": [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]}
                     for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(),
                                        strict=True)]
            gdets, post = [], []
            with torch.no_grad():
                for k in range(0, len(prompts), a.batch):
                    ps = prompts[k:k + a.batch]
                    inp = proc(images=[img] * len(ps), text=[f"{p}." for p in ps], padding=True,
                               return_tensors="pt").to("cuda")
                    res = gd(**inp)
                    post += proc.post_process_grounded_object_detection(
                        res, inp.input_ids, threshold=a.thr, text_threshold=a.thr, target_sizes=[(h, w)] * len(ps))
            for p, pp in zip(prompts, post, strict=True):
                for b, s in zip(pp["boxes"].tolist(), pp["scores"].tolist(), strict=True):
                    gdets.append({"label": p, "conf": round(float(s), 3),
                                  "box": [round(max(0.0, b[0]) / w, 4), round(max(0.0, b[1]) / h, 4),
                                          round(min(w, b[2]) / w, 4), round(min(h, b[3]) / h, 4)]})
            f.write(json.dumps({"name": row["name"], "yolo": ydets, "gdino": gdets}) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(index)} {time.perf_counter() - t:.0f} s", flush=True)
    print("done", out_p)


# ---------------------------------------------------------------- classify
# CLIP prompts describe the REAL objects (as seen in jjjff/lekiwi-all), not the sim renders.
# Which real screwdriver is "phillips" vs "slotted" cannot be seen from the front camera:
# SCREWDRIVER_MAP below is an assumption (see the report / --help of merge).
CLIP_PROMPTS = {
    "blue box": ["a bright blue ribbed plastic storage box"],
    "green box": ["a lime green ribbed plastic storage box"],
    "white bin": ["a white wire mesh pen holder cup"],
    "blue marker": ["a white marker pen with a blue cap", "a blue marker pen"],
    "red marker": ["a red marker pen", "a white marker pen with a red cap"],
    "screw": ["a small metal screw", "a silver metal bolt"],
    "screwdriver_yellow": ["a screwdriver with a yellow and black handle"],
    "screwdriver_clear": ["a screwdriver with a transparent blue handle"],
    "box cutter": ["a black and white box cutter utility knife"],
    "_gripper": ["a white 3D printed robot gripper claw", "part of a white robot arm with a black servo motor"],
    "_bg": ["a blank grey wall", "an empty white table surface", "a piece of yellow tape on a wall",
            "a small black circuit board with wires", "a dark door"],
}


def cluster_props(rec: dict, g_thr: float, y_thr: float) -> list[dict]:
    """Group proposals (any prompt) with IoU >= 0.55; keep the per-prompt max scores of each group."""
    cands = [("g", d) for d in rec["gdino"] if d["conf"] >= g_thr] + \
            [("y", d) for d in rec["yolo"] if d["conf"] >= y_thr]
    cands.sort(key=lambda x: -x[1]["conf"])
    groups: list[dict] = []
    for src, d in cands:
        b = d["box"]
        if (b[2] - b[0]) * (b[3] - b[1]) > 0.6 or b[2] - b[0] < 0.008 or b[3] - b[1] < 0.008:
            continue
        for g in groups:
            if iou(g["box"], b) >= 0.55:
                break
        else:
            g = {"box": b, "gd": {}, "yo": {}, "box_src": src}
            groups.append(g)
        key = "gd" if src == "g" else "yo"
        g[key][d["label"]] = max(g[key].get(d["label"], 0.0), d["conf"])
        if src == "y" and g["box_src"] == "g" and d["label"] in CONTAINERS:
            g["box"], g["box_src"] = b, "y"   # sim YOLO's container boxes are tighter
    return groups


def colour_fracs(hsv, box) -> dict:
    import numpy as np  # noqa: PLC0415

    h, w = hsv.shape[:2]
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), max(int(box[0] * w) + 1, int(box[2] * w)), \
        max(int(box[1] * h) + 1, int(box[3] * h))
    c = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
    H, S, V = c[:, 0], c[:, 1], c[:, 2]
    n = max(1, len(c))
    f = lambda m: round(float(m.sum()) / n, 3)  # noqa: E731
    return {"lime": f((H >= 33) & (H <= 50) & (S >= 90) & (V >= 100)),
            "blue": f((H >= 95) & (H <= 115) & (S >= 130) & (V >= 80)),
            "red": f(((H <= 8) | (H >= 170)) & (S >= 120) & (V >= 70)),
            "yellow": f((H >= 18) & (H <= 32) & (S >= 120) & (V >= 120)),
            "white": f((S <= 40) & (V >= 170)),
            "dark": f(V <= 60)}


def classify(a) -> None:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import CLIPModel, CLIPProcessor  # noqa: PLC0415

    frames, work = Path(a.frames), Path(a.work)
    props = read_jsonl(work / "proposals.jsonl")
    if a.split:
        split = {r["name"]: r["split"] for r in read_jsonl(frames / f"index_{a.camera}.jsonl")}
        props = [r for r in props if split[r["name"]] == a.split]
    dev = a.device
    model = CLIPModel.from_pretrained(a.clip).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    keys = list(CLIP_PROMPTS)
    texts = [t for k in keys for t in CLIP_PROMPTS[k]]
    owner = [k for k in keys for _ in CLIP_PROMPTS[k]]
    with torch.no_grad():
        tf = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True).to(dev))
        tf = getattr(tf, "pooler_output", tf)
        tf = tf / tf.norm(dim=-1, keepdim=True)
    out = []
    t = time.perf_counter()
    for i, rec in enumerate(props):
        groups = cluster_props(rec, a.g_thr, a.y_thr)
        bgr = cv2.imread(str(frames / a.camera / f"{rec['name']}.jpg"))
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        w, h = img.size
        crops = []
        for g in groups:
            b = g["box"]
            pw, ph = 0.1 * (b[2] - b[0]) + 0.01, 0.1 * (b[3] - b[1]) + 0.01
            crops.append(img.crop((max(0, (b[0] - pw) * w), max(0, (b[1] - ph) * h),
                                   min(w, (b[2] + pw) * w), min(h, (b[3] + ph) * h))))
            g["col"] = colour_fracs(hsv, b)
        if crops:
            with torch.no_grad():
                f = model.get_image_features(**proc(images=crops, return_tensors="pt").to(dev))
                f = getattr(f, "pooler_output", f)
                f = f / f.norm(dim=-1, keepdim=True)
                logits = (100.0 * f @ tf.T).cpu().numpy()
            for g, lg in zip(groups, logits, strict=True):
                per = {k: float(np.max(lg[[j for j, o in enumerate(owner) if o == k]])) for k in keys}
                m = max(per.values())
                e = {k: np.exp(v - m) for k, v in per.items()}
                z = sum(e.values())
                g["clip"] = {k: round(float(v / z), 3) for k, v in e.items()}
        out.append({"name": rec["name"], "groups": groups})
        if i % 200 == 0:
            print(f"{i}/{len(props)} {time.perf_counter() - t:.0f} s", flush=True)
    write_jsonl(work / "groups.jsonl", out)
    print("done", work / "groups.jsonl")


# ---------------------------------------------------------------- merge
# ASSUMPTION (not visible on the front camera, to confirm with the team): the yellow/black-handled
# screwdriver is the "phillips screwdriver", the transparent-blue-handled one the "slotted screwdriver".
SCREWDRIVER_MAP = {"screwdriver_yellow": "phillips screwdriver", "screwdriver_clear": "slotted screwdriver"}
ITEM_KEYS = ["blue marker", "red marker", "screw", "screwdriver_yellow", "screwdriver_clear", "box cutter"]


def task_category(task: str) -> str:
    t = task.lower()
    return "screw" if "screw" in t else "marker" if "marker" in t else "tool"


def key_category(k: str) -> str:
    return "screw" if k == "screw" else "marker" if "marker" in k else "tool"


def decide(g: dict, task: str, p) -> tuple[str | None, float, str]:
    """One proposal group -> (label or None, quality 0..1, reason)."""
    c, col, b = g.get("clip", {}), g["col"], g["box"]
    bw, bh = b[2] - b[0], b[3] - b[1]
    yo = g["yo"]
    # containers: colour first (the real boxes are saturated lime / blue), mesh cup by CLIP / sim YOLO
    if col["lime"] >= p.lime and col["lime"] > col["yellow"] and col["lime"] > col["blue"] and bw >= 0.08 \
            and col["dark"] < 0.15 and c.get("green box", 0) >= 0.2:   # not the yellow/black screwdriver handle
        return "green box", min(1.0, col["lime"] * 2), "lime"
    if col["blue"] >= p.blue and bw >= 0.08 and bh >= 0.06 and c.get("blue box", 0) >= 0.2:
        return "blue box", min(1.0, col["blue"] * 2), "blue"
    if c.get("white bin", 0) >= p.bin or (yo.get("white bin", 0) >= 0.5 and c.get("white bin", 0) >= 0.2):
        return "white bin", c.get("white bin", 0), "clip/yolo bin"
    if c.get("_gripper", 0) >= p.gripper or c.get("_bg", 0) >= p.bg:
        return None, 0.0, "gripper/bg"
    if bw * bh > 0.15:
        return None, 0.0, "too big for an item"
    if bh < 0.04 and bw / max(bh, 1e-6) > 8:   # thin strips along box rims
        return None, 0.0, "thin strip"
    if col["dark"] >= p.dark:   # black tripod / door / servo in the frame corners
        return None, 0.0, "dark"
    cat = task_category(task)
    s = {k: c.get(k, 0.0) * (p.prior if key_category(k) == cat else 1.0) for k in ITEM_KEYS}
    # colour sanity checks
    if col["red"] < 0.01:
        s["red marker"] *= 0.3
    if col["yellow"] < 0.02:
        s["screwdriver_yellow"] *= 0.3
    elif col["yellow"] >= 0.04 and col["lime"] < 0.1:   # the yellow/black handle is the only yellow item
        s["screwdriver_yellow"] *= 3.0
    if col["blue"] < 0.01:
        s["blue marker"] *= 0.5
        s["screwdriver_clear"] *= 0.5
    k = max(s, key=s.get)
    tot = sum(s.values())
    q = s[k] / tot if tot else 0.0
    support = max([v for kk, v in g["gd"].items() if kk != GRIPPER] + [0.0])
    item_mass = sum(c.get(x, 0.0) for x in ITEM_KEYS)
    if item_mass < p.item_mass or support < p.support:
        return None, 0.0, f"weak item {item_mass:.2f}/{support:.2f}"
    return SCREWDRIVER_MAP.get(k, k), round(q * min(1.0, item_mass / 0.7), 3), f"clip {k}"


def merge(a) -> None:
    frames, work = Path(a.frames), Path(a.work)
    index = {r["name"]: r for r in read_jsonl(frames / f"index_{a.camera}.jsonl")}
    vlm = {r["name"]: r["dets"] for r in read_jsonl(work / "vlm.jsonl")} if a.vlm else {}
    out, unc = [], []
    for rec in read_jsonl(work / "groups.jsonl"):
        task = index[rec["name"]]["task"]
        boxes = []
        for g in rec["groups"]:
            lab, q, why = decide(g, task, a)
            if lab:
                boxes.append({"label": lab, "box": g["box"], "q": q, "src": why})
        # same label overlapping / contained -> keep the larger-quality one
        # containers first, then by quality; cross-label duplicates keep the earlier one
        # (containers: high quality first, then large first; items: by quality)
        boxes.sort(key=lambda x: (x["label"] not in CONTAINERS, -round(x["q"], 1),
                                  -(x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1])))
        keep: list[dict] = []
        for x in boxes:
            if any((y["label"] == x["label"] and (iou(x["box"], y["box"]) > 0.3 or inside(x["box"], y["box"]) > 0.7
                                                   or inside(y["box"], x["box"]) > 0.7))
                   or (iou(x["box"], y["box"]) > 0.45) for y in keep):
                continue
            area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
            if x["label"] in CONTAINERS and any(y["label"] in CONTAINERS and inside(y["box"], x["box"]) > 0.6
                                                and area(x["box"]) < 3 * area(y["box"]) for y in keep):
                continue   # e.g. a "green box" drawn around the white bin standing in front of it
            if x["label"] in CONTAINERS and any(
                    y["label"] == x["label"] and area(x["box"]) < 0.3 * area(y["box"])
                    and min(x["box"][2], y["box"][2]) - max(x["box"][0], y["box"][0]) > 0.6 * (x["box"][2] - x["box"][0])
                    for y in keep):
                continue   # a small second box of the same container (e.g. a marker tip above the bin)
            # convention: items already inside the white bin (seen through the mesh) are not labelled
            if x["label"] not in CONTAINERS and any(y["label"] == "white bin" and inside(x["box"], y["box"]) > 0.6
                                                    for y in keep):
                continue
            keep.append(x)
        if rec["name"] in vlm:   # Gemini's answer replaces the item labels of an uncertain frame
            items = [d for d in vlm[rec["name"]] if d["label"] not in CONTAINERS]
            keep = [x for x in keep if x["label"] in CONTAINERS]
            for d in items:
                # snap Gemini's (loose) box to an overlapping proposal box when there is one
                best = max(rec["groups"], key=lambda g: iou(g["box"], d["box"]), default=None)
                box = best["box"] if best and iou(best["box"], d["box"]) > 0.4 else d["box"]
                keep.append({"label": d["label"], "box": box, "q": 0.8, "src": "vlm"})
        if any(x["q"] < a.uncertain and x["label"] not in CONTAINERS for x in keep):
            unc.append({"name": rec["name"], "split": index[rec["name"]]["split"]})
        out.append({"name": rec["name"], "boxes": keep})
    write_jsonl(work / "labels.jsonl", out)
    write_jsonl(work / "uncertain.jsonl", unc)
    from collections import Counter  # noqa: PLC0415
    cnt = Counter(x["label"] for r in out for x in r["boxes"])
    print(f"{len(out)} frames, {sum(cnt.values())} boxes {dict(sorted(cnt.items()))}; {len(unc)} uncertain frames")


# ---------------------------------------------------------------- vlm (PAID)
# Gemini gets descriptions of the real objects; its answers are mapped back to the class names.
VLM_LABELS = {"blue box": "blue box", "green box": "lime green box", "white bin": "white wire-mesh bin",
              "blue marker": "marker pen with blue cap", "red marker": "marker pen with red cap",
              "screw": "metal screw",
              "phillips screwdriver": "screwdriver with yellow and black handle",
              "slotted screwdriver": "screwdriver with transparent blue handle",
              "box cutter": "box cutter knife"}


def vlm(a) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _common import config, openrouter, paid_guard, report_cost  # noqa: PLC0415
    from lekiwi_control.cap.llm import LlmError  # noqa: PLC0415
    from lekiwi_control.cap.vision import vlm_detect  # noqa: PLC0415

    paid_guard(a, f"up to {a.max_calls} Gemini calls via OpenRouter")
    work, frames = Path(a.work), Path(a.frames)
    out_p, log_p = work / "vlm.jsonl", work / "vlm_calls.log"
    used = len(log_p.read_text().splitlines()) if log_p.exists() else 0
    budget = min(a.max_calls, a.hard_cap - used)
    done = {r["name"] for r in read_jsonl(out_p)}
    todo = [r["name"] for r in read_jsonl(work / "uncertain.jsonl")
            if r["split"] in a.splits and r["name"] not in done]
    random.Random(0).shuffle(todo)
    llm = openrouter(config(), max_tokens=600, temperature=0.0)
    if a.model:
        llm.model = a.model
    back = {v: k for k, v in VLM_LABELS.items()}
    n = 0
    with out_p.open("a") as f, log_p.open("a") as lg:
        for name in todo:
            if n >= budget:
                break
            n += 1
            lg.write(name + "\n")
            lg.flush()
            try:
                dets = vlm_detect(llm, (frames / f"{name}.jpg").read_bytes(), list(VLM_LABELS.values()))
            except LlmError as exc:
                print(name, "error", str(exc)[:120])
                continue
            for d in dets:
                d["label"] = back[d["label"]]
            f.write(json.dumps({"name": name, "dets": dets}) + "\n")
            f.flush()
    print(f"{n} calls this run, {used + n} in total (hard cap {a.hard_cap})")
    report_cost(llm)


# ---------------------------------------------------------------- edit / export
def edit(a) -> None:
    """Hand corrections: {name: [boxes...]} replaces a frame's boxes; {name: {"drop": [i], "relabel":
    {"i": label}, "add": [{"label", "box"}]}} patches them (indices as drawn on the sheets)."""
    work = Path(a.work)
    rows = read_jsonl(Path(a.labels))
    fixes = json.loads(Path(a.fixes).read_text())
    n = 0
    for r in rows:
        fx = fixes.get(r["name"])
        if fx is None:
            continue
        n += 1
        if isinstance(fx, list):
            r["boxes"] = [{"label": x["label"], "box": x["box"], "q": 1.0, "src": "hand"} for x in fx]
            continue
        bx = r["boxes"]
        for i, lab in fx.get("relabel", {}).items():
            bx[int(i)] = {**bx[int(i)], "label": lab, "q": 1.0, "src": "hand"}
        drop = {int(i) for i in fx.get("drop", [])}
        bx = [x for i, x in enumerate(bx) if i not in drop]
        bx += [{"label": x["label"], "box": x["box"], "q": 1.0, "src": "hand"} for x in fx.get("add", [])]
        r["boxes"] = bx
    bad = [x["label"] for r in rows for x in r["boxes"] if x["label"] not in CLASSES]
    if bad:
        sys.exit(f"unknown labels in fixes: {set(bad)}")
    write_jsonl(Path(a.out) if a.out else work / "labels_fixed.jsonl", rows)
    print(f"{n} frames corrected")


def export(a) -> None:
    import shutil  # noqa: PLC0415

    frames, out = Path(a.frames), Path(a.out)
    index = {r["name"]: r for r in read_jsonl(frames / f"index_{a.camera}.jsonl")}
    labels = {r["name"]: r["boxes"] for r in read_jsonl(Path(a.labels))}
    if a.test_labels:   # reviewed test split overrides
        labels.update({r["name"]: r["boxes"] for r in read_jsonl(Path(a.test_labels))})
    cnt = {}
    for name, boxes in labels.items():
        sp = index[name]["split"]
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy(frames / a.camera / f"{name}.jpg", out / "images" / sp / f"{name}.jpg")
        lines = []
        for x in boxes:
            u0, v0, u1, v1 = x["box"]
            lines.append(f"{CLASSES.index(x['label'])} {(u0 + u1) / 2:.5f} {(v0 + v1) / 2:.5f} "
                         f"{u1 - u0:.5f} {v1 - v0:.5f}")
        (out / "labels" / sp / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        cnt[sp] = cnt.get(sp, 0) + 1
    train = [str((out / "images" / "train").resolve())] + [str(Path(p).resolve()) for p in a.mix]
    yaml = [f"path: {out.resolve()}", "train:"] + [f"  - {t}" for t in train] + \
           [f"val: {(out / 'images' / 'val').resolve()}", f"test: {(out / 'images' / 'test').resolve()}", "names:"] + \
           [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"{cnt} -> {out / 'data.yaml'}")


# ---------------------------------------------------------------- sheet
COLOURS = {"blue box": (255, 120, 0), "blue marker": (255, 200, 80), "box cutter": (0, 200, 255),
           "green box": (0, 220, 0), "phillips screwdriver": (0, 120, 255), "red marker": (40, 40, 255),
           "screw": (255, 0, 255), "slotted screwdriver": (160, 0, 200), "white bin": (230, 230, 230)}  # BGR


def sheet(a) -> None:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    frames = Path(a.frames)
    index = {r["name"]: r for r in read_jsonl(frames / f"index_{a.camera}.jsonl")}
    labels = {r["name"]: r["boxes"] for r in read_jsonl(Path(a.labels))} if a.labels else {}
    if a.names:
        names = [n for n in Path(a.names).read_text().split() if n in index]
    else:
        names = [n for n, r in index.items() if a.split in (None, r["split"])]
        if a.sample:
            names = sorted(random.Random(a.seed).sample(names, min(a.sample, len(names))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = a.cols * a.rows
    for s in range(0, len(names), per):
        tiles = []
        for n in names[s:s + per]:
            img = cv2.imread(str(frames / a.camera / f"{n}.jpg"))
            img = cv2.resize(img, (a.width, round(img.shape[0] * a.width / img.shape[1])))
            th, tw = img.shape[:2]
            for i, b in enumerate(labels.get(n, [])):
                c = COLOURS.get(b["label"], (0, 255, 255))
                u = b["box"]
                p0, p1 = (round(u[0] * tw), round(u[1] * th)), (round(u[2] * tw), round(u[3] * th))
                cv2.rectangle(img, p0, p1, c, 2)
                txt = f"{i}:{b['label']}"
                ty = p0[1] + 14 if p0[1] < 34 else p0[1] - 4
                cv2.putText(img, txt, (p0[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, txt, (p0[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
            r = index[n]
            cv2.rectangle(img, (0, 0), (tw, 18), (20, 20, 20), -1)
            cv2.putText(img, f"{n} {r['task']}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                        cv2.LINE_AA)
            tiles.append(img)
        th, tw = tiles[0].shape[:2]
        while len(tiles) % a.cols:
            tiles.append(np.zeros((th, tw, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
        p = out / f"sheet_{s // per:03d}.jpg"
        cv2.imwrite(str(p), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    print(f"{len(names)} frames -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sheet")
    p.add_argument("--frames", required=True)
    p.add_argument("--camera", default="front")
    p.add_argument("--labels", default=None, help="labels jsonl to draw")
    p.add_argument("--names", default=None, help="file with frame names (else --split / --sample)")
    p.add_argument("--split", default=None)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--rows", type=int, default=3)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--out", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--frames", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--camera", default="front")
    p.add_argument("--weights", required=True, help="sim YOLO best.pt")
    p.add_argument("--gdino", default="IDEA-Research/grounding-dino-base")
    p.add_argument("--thr", type=float, default=0.2)
    p.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                   help="process frames i %% N == K into proposals.sK.jsonl (one per GPU); cat them after")
    p.add_argument("--batch", type=int, default=4, help="prompts per Grounding DINO batch (GPU memory)")
    p = sub.add_parser("classify")
    p.add_argument("--frames", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--camera", default="front")
    p.add_argument("--clip", default="openai/clip-vit-large-patch14")
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", default=None, help="only frames of this split")
    p.add_argument("--g-thr", type=float, default=0.3)
    p.add_argument("--y-thr", type=float, default=0.25)
    p = sub.add_parser("merge")
    p.add_argument("--frames", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--camera", default="front")
    p.add_argument("--vlm", action="store_true", help="use <work>/vlm.jsonl for uncertain frames")
    p.add_argument("--lime", type=float, default=0.25)
    p.add_argument("--blue", type=float, default=0.3)
    p.add_argument("--bin", type=float, default=0.5)
    p.add_argument("--gripper", type=float, default=0.4)
    p.add_argument("--bg", type=float, default=0.5)
    p.add_argument("--dark", type=float, default=0.45, help="reject items with this fraction of dark pixels")
    p.add_argument("--prior", type=float, default=1.5, help="weight of the episode task's object category")
    p.add_argument("--item-mass", type=float, default=0.45)
    p.add_argument("--support", type=float, default=0.3, help="min Grounding DINO score (any object prompt)")
    p.add_argument("--uncertain", type=float, default=0.5)
    p = sub.add_parser("vlm")
    p.add_argument("--frames", required=True, help="dir with <name>.jpg (local copy)")
    p.add_argument("--work", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--max-calls", type=int, default=50)
    p.add_argument("--hard-cap", type=int, default=400, help="total calls over all runs (vlm_calls.log)")
    p.add_argument("--model", default="google/gemini-2.5-flash-lite")
    p.add_argument("--yes", action="store_true", help="spend the money")
    p = sub.add_parser("edit")
    p.add_argument("--work", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--fixes", required=True)
    p.add_argument("--out", default=None)
    p = sub.add_parser("export")
    p.add_argument("--frames", required=True)
    p.add_argument("--camera", default="front")
    p.add_argument("--labels", required=True)
    p.add_argument("--test-labels", default=None)
    p.add_argument("--mix", nargs="*", default=[], help="extra train image dirs (e.g. the sim train set)")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"propose": propose, "classify": classify, "merge": merge, "sheet": sheet, "vlm": vlm, "edit": edit,
     "export": export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
