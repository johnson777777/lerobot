#!/usr/bin/env python
"""PAID (one call, the full system prompt + first observation). Does the model answer in our format
with code that compiles? The code is NOT run. Prompt from the real seat table and config; the
observation uses a saved sim frame's ground truth as detections (+ the front image if cap.send_images).

    python scripts/checks/agent_turn.py --yes [--frame centre_000]
"""

from __future__ import annotations

import argparse
import math
import time

from _common import ROOT, config, frame, openrouter, paid_guard, report_cost

from lekiwi_control.cap.llm import parse_reply
from lekiwi_control.cap.prompts import CapPrompts, format_observation, task_fill
from lekiwi_control.cap.vision import image_part
from lekiwi_control.navigation.slots import SlotTable
from lekiwi_control.perception.detections import CategoryMap

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--yes", action="store_true")
ap.add_argument("--frame", default="centre_000")
a = ap.parse_args()
paid_guard(a, "one OpenRouter call with the full CaP prompt")
cfg = config()
cats = CategoryMap.load(cfg.resolve(cfg.paths.categories))
slots = SlotTable.load(cfg.resolve(cfg.paths.slots), cats)
fill = task_fill(slots, cats, cfg.cap, cfg.task.time_limit_s if hasattr(cfg.task, "time_limit_s") else 600.0, 70.0)
prompts = CapPrompts(cfg.resolve(cfg.cap.prompts_dir), cfg.cap.task)
system = prompts.system(fill)
jpeg, gt = frame(a.frame)
dets = [{"label": o["label"], "category": o["category"], "kind": o["kind"], "bearing_deg": round(o["bearing_deg"], 1),
         "distance_m": round(o["distance_m"], 3), "conf": 1.0, "box": o["box"], "warning": None}
        for o in gt["objects"] if o["box"]]
totals: dict[str, int] = {}
for s in slots.items():
    totals[s.category] = totals.get(s.category, 0) + 1
obs = format_observation(600.0, 600.0, {"x": 0.0, "y": 0.0, "heading_deg": 0.0}, None,
                         {"placed": {c: 0 for c in totals}, "total": totals}, dets, "(empty)")
user_text = prompts.first_turn(obs)
content = [{"type": "text", "text": user_text}] + ([image_part(jpeg)] if cfg.cap.send_images else [])
llm = openrouter(cfg)
t = time.monotonic()
out = llm.complete([{"role": "system", "content": system}, {"role": "user", "content": content}])
dt = time.monotonic() - t
r = parse_reply(out)
print(f"system prompt {len(system)} chars, first turn {len(user_text)} chars, {dt:.1f} s\n")
print(out[:3000] + ("\n...[cut]" if len(out) > 3000 else ""))
print(f"\ndecision: {r.decision}  problem: {r.problem}")
if r.code is not None:
    try:
        compile(r.code, "<agent>", "exec")
        print(f"code: {len(r.code.splitlines())} lines, compiles OK (not run)")
    except SyntaxError as exc:
        print(f"code does NOT compile: {exc}")
(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "agent_turn_reply.md").write_text(out)
print(f"reply saved to outputs/agent_turn_reply.md; blind zone in the prompt: {'BLIND ZONE' in system}")
_ = math
report_cost(llm)
