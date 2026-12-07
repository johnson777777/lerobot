#!/usr/bin/env python
"""FREE. Write the full CaP prompt to outputs/cap_prompt.md: system prompt (robot, task, coding rules,
API doc, reply format) + an example first user message. Open it in VS Code to read what the model gets.

    python scripts/checks/show_prompt.py [--frame centre_000]   # detections from a saved sim frame, if present
"""

from __future__ import annotations

import argparse
import json

from _common import ROOT, build_prompt, config

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frame", default="centre_000")
ap.add_argument("--out", default=str(ROOT / "outputs" / "cap_prompt.md"))
a = ap.parse_args()
gt_path = ROOT / "outputs" / "frames" / f"{a.frame}.json"
gt = json.loads(gt_path.read_text()) if gt_path.exists() else None
system, first = build_prompt(config(), gt)
out = ROOT / "outputs" / "cap_prompt.md" if a.out is None else __import__("pathlib").Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(f"# System prompt ({len(system)} characters)\n\n{system}\n\n---\n\n"
               f"# First user message (example{', detections from sim frame ' + a.frame if gt else ', no detections'})\n\n"
               f"{first}\n")
print(f"{out}  (system {len(system)} chars, ~{len(system) // 4} tokens; first message {len(first)} chars)")
