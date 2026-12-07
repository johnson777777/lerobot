#!/usr/bin/env python
"""PAID (one call with one image). Does the model accept our images, and what does it see?
Uses ask_vision() (cap/vision.py) on a saved sim frame; prints the ground truth to compare.

    python scripts/checks/image_ping.py --yes [--frame centre_090]
"""

from __future__ import annotations

import argparse
import time

from _common import config, frame, openrouter, paid_guard, report_cost

from lekiwi_control.cap.vision import ask_vision

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--yes", action="store_true")
ap.add_argument("--frame", default="centre_090")
a = ap.parse_args()
paid_guard(a, "one OpenRouter call with an image")
jpeg, gt = frame(a.frame)
llm = openrouter(config(), max_tokens=1500, temperature=0.0)
t = time.monotonic()
ans = ask_vision(llm, jpeg, "List the objects on the floor and where each is (left / centre / right, near / far).")
print(f"frame {a.frame} ({len(jpeg) // 1024} KB), {time.monotonic() - t:.1f} s\nmodel: {ans}")
print("truth:", [(o["label"], round(o["bearing_deg"]), o["distance_m"]) for o in gt["objects"] if o["box"]],
      "(bearing deg, + = left; distance m)")
report_cost(llm)
