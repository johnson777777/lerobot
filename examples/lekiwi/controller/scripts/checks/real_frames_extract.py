#!/usr/bin/env python
"""FREE (no API calls). Extract camera frames from a LeRobot v3 dataset (e.g. jjjff/lekiwi-all) at ~1 fps.

Runs where the dataset is (lab server); needs pandas + pyarrow and an ffmpeg with an AV1 decoder
(dav1d / libaom). The dataset is untrusted data: nothing from it is executed; run with `python -I`.

    python -I real_frames_extract.py --root <dataset dir> --out <frames dir> --camera front --fps 1

v3 packs many episodes per mp4: meta/episodes/*.parquet gives each episode's video file and its
from/to timestamps; the episode's task string is the `tasks` column. One ffmpeg call per episode
(-ss to the episode start, fps filter), skipping the first and last 0.5 s.

Split: by BLOCKS of --block consecutive episodes, never by frame. Recorded grab/place episodes
come in consecutive pairs of the same scene, so a plain per-episode split would put near-identical
frames in train and test. Blocks are stratified by their dominant object (screw / marker / tool)
and assigned train/val/test with --split fractions (seeded).

Writes <out>/<camera>/<name>.jpg and <out>/index_<camera>.jsonl with one row per frame:
{"name", "episode", "t" (s from episode start), "task", "split"}.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def obj_of(task: str) -> str:
    t = task.lower()
    return "screw" if "screw" in t else "marker" if "marker" in t else "tool"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="LeRobot v3 dataset dir (meta/, videos/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", default="front", help="observation.images.<camera>")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--block", type=int, default=6, help="consecutive episodes per split unit")
    ap.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], help="train val test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N episodes (smoke test)")
    a = ap.parse_args()
    import pandas as pd  # noqa: PLC0415

    root, out = Path(a.root), Path(a.out)
    key = f"videos/observation.images.{a.camera}"
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    if a.limit:
        eps = eps.head(a.limit)

    # split by blocks of consecutive episodes, stratified by the block's dominant object
    blocks: dict[int, list] = defaultdict(list)
    for _, r in eps.iterrows():
        blocks[int(r.episode_index) // a.block].append(r)
    by_obj: dict[str, list[int]] = defaultdict(list)
    for b, rows in blocks.items():
        by_obj[Counter(obj_of(r.tasks[0]) for r in rows).most_common(1)[0][0]].append(b)
    rng = random.Random(a.seed)
    split_of: dict[int, str] = {}
    for obj in sorted(by_obj):
        bs = sorted(by_obj[obj])
        rng.shuffle(bs)
        n_te = max(1, round(a.split[2] * len(bs)))
        n_va = max(1, round(a.split[1] * len(bs)))
        for i, b in enumerate(bs):
            split_of[b] = "test" if i < n_te else "val" if i < n_te + n_va else "train"

    img_dir = out / a.camera
    img_dir.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for _, r in eps.iterrows():
        ep = int(r.episode_index)
        video = root / key / f"chunk-{int(r[key + '/chunk_index']):03d}" / \
            f"file-{int(r[key + '/file_index']):03d}.mp4"
        t0, t1 = float(r[key + "/from_timestamp"]), float(r[key + "/to_timestamp"])
        dur = t1 - t0 - 1.0
        if dur <= 0:
            continue
        pattern = img_dir / f"e{ep:03d}_%02d.jpg"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t0 + 0.5:.3f}", "-i", str(video),
                        "-t", f"{dur:.3f}", "-vf", f"fps={a.fps}", "-q:v", "2", "-start_number", "0",
                        str(pattern)], check=True)
        k = 0
        while (img_dir / f"e{ep:03d}_{k:02d}.jpg").exists():
            rows_out.append({"name": f"e{ep:03d}_{k:02d}", "episode": ep, "t": round(0.5 + k / a.fps, 2),
                             "task": r.tasks[0], "split": split_of[ep // a.block]})
            k += 1
    (out / f"index_{a.camera}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows_out))
    c = Counter((x["split"]) for x in rows_out)
    ce = Counter((split_of[int(r.episode_index) // a.block], obj_of(r.tasks[0])) for _, r in eps.iterrows())
    print(f"{len(rows_out)} frames {dict(c)}; episodes per (split, object): {dict(sorted(ce.items()))}")


if __name__ == "__main__":
    main()
