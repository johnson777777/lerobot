#!/usr/bin/env python
"""PAID (one call per frame, default 6 frames). Gemini boxes (detect_obs_vlm) vs the sim ground truth.

    python scripts/checks/vlm_detect_sim.py --yes [--frames centre_090 screw_1_back ...]

Writes outputs/det/gemini.json in the bench_detectors.py format, then scores like detector_sim.py
(on the chosen frames only). Simulation frames only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from _common import ROOT, config, frame, openrouter, paid_guard, report_cost

from lekiwi_control.cap.llm import LlmError
from lekiwi_control.cap.vision import vlm_detect

DEFAULT = ["centre_090", "centre_135", "centre_270", "blue_marker_back", "tool_phillips_back", "screw_1_back"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--yes", action="store_true")
ap.add_argument("--frames", nargs="+", default=DEFAULT)
a = ap.parse_args()
paid_guard(a, f"{len(a.frames)} OpenRouter calls with an image each")
fdir = ROOT / "outputs" / "frames"
labels = sorted({o["label"] for n in json.loads((fdir / "index.json").read_text())["frames"]
                 for o in json.loads((fdir / f"{n}.json").read_text())["objects"]})
llm = openrouter(config(), max_tokens=4000, temperature=0.0)
rec = {"model": llm.model, "camera": "front", "load_s": 0.0, "thr": 0.0, "frames": {}}
times = []
for n in a.frames:
    jpeg, _ = frame(n)
    t = time.monotonic()
    try:
        dets = vlm_detect(llm, jpeg, labels)
    except LlmError as exc:
        print(f"{n}: {exc}")
        dets = []
    times.append(1000 * (time.monotonic() - t))
    rec["frames"][n] = {"ms": round(times[-1]), "dets": dets}
    print(f"{n:22s} {times[-1] / 1000:.1f} s  {[d['label'] for d in dets]}")
rec["median_ms"] = sorted(times)[len(times) // 2]
out = ROOT / "outputs" / "det_gemini"
out.mkdir(parents=True, exist_ok=True)
(out / "gemini.json").write_text(json.dumps(rec, indent=1))
sub = fdir.parent / "frames_gemini_subset"
sub.mkdir(exist_ok=True)
idx = json.loads((fdir / "index.json").read_text())
idx["frames"] = a.frames
(sub / "index.json").write_text(json.dumps(idx))
for n in a.frames:
    (sub / f"{n}.json").write_text((fdir / f"{n}.json").read_text())
subprocess.run([sys.executable, str(ROOT / "scripts" / "checks" / "detector_sim.py"), "--frames", str(sub),
                "--det", str(out), "--thr", "0.0", "0.5"], check=False)
report_cost(llm)
