#!/usr/bin/env python
"""FREE (no paid calls). Is the CaP setup complete? Checks configs/default.yaml + configs/local.yaml:

- LLM: provider, model id, an OpenRouter key present (never printed);
- camera: cap.camera complete; field of view and blind zone;
- prompts: the system prompt renders with every placeholder filled;
- detector: cap.detector.source; for `service`, GET /health on cap.detector.url (free, local tunnel);
- vision tools: enabled, model, call limit.

    python scripts/checks/check_config.py        # exit code 1 if something is missing
"""

from __future__ import annotations

import math
import os
import re
import sys

from _common import ROOT, build_prompt, config

problems: list[str] = []


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


def bad(msg: str) -> None:
    print(f"  FAIL  {msg}")
    problems.append(msg)


cfg = config()
print("LLM (cap.llm)")
c = cfg.cap.llm
ok(f"provider {c.provider}")
if c.provider == "openrouter":
    if not c.model or c.model.startswith("<"):
        bad(f"model id not set (cap.llm.model = {c.model!r})")
    else:
        ok(f"model {c.model}")
    key = os.environ.get(c.api_key_env, "").strip()
    src = f"${c.api_key_env}"
    if not key and c.api_key_file:
        p = c.api_key_file if c.api_key_file.is_absolute() else ROOT / c.api_key_file
        key = p.read_text().strip() if p.exists() else ""
        src = "cap.llm.api_key_file"
        if p.exists() and (p.stat().st_mode & 0o077):
            bad(f"key file readable by others: chmod 600 {p}")
    ok(f"key found ({src})") if key else bad(f"no key: set ${c.api_key_env} or cap.llm.api_key_file")

print("Camera (cap.camera)")
try:
    from lekiwi_control.cap.geometry import CameraGeometry

    cam = CameraGeometry.from_config(cfg.cap.camera)
    near = cam.floor_point(cam.cx, cam.height - 1)
    ok(f"{cam.width}x{cam.height}, horizontal FOV {math.degrees(2 * math.atan(cam.width / 2 / cam.fx)):.1f} deg, "
       f"lens {cam.t[2]:.3f} m up; floor visible from {float(math.hypot(*near)):.2f} m" if near is not None
       else "camera looks above the horizon at the image bottom: check pitch_down_deg")
except ValueError as exc:
    bad(str(exc))

print("Prompts")
try:
    system, first = build_prompt(cfg)
    left = sorted(set(re.findall(r"\{[a-z_]+\}", system + first)))
    bad(f"unfilled placeholders: {left}") if left else ok(f"system prompt {len(system)} chars (~{len(system) // 4} tokens)")
except Exception as exc:  # noqa: BLE001
    bad(f"prompt does not render: {exc}")

print("Detector (cap.detector)")
d = cfg.cap.detector
ok(f"source {d.source}")
if d.source == "service":
    if not d.url:
        bad("cap.detector.url not set")
    else:
        from lekiwi_control.cap.detector_client import DetectorClient, DetectorError

        try:
            h = DetectorClient(d.url, 5.0).health()
            labels = {s.label for s in __import__("lekiwi_control.navigation.slots", fromlist=["SlotTable"]).SlotTable.load(
                cfg.resolve(cfg.paths.slots),
                __import__("lekiwi_control.perception.detections", fromlist=["CategoryMap"]).CategoryMap.load(
                    cfg.resolve(cfg.paths.categories))).seats}
            missing = sorted(labels - set(h.get("classes", [])))
            ok(f"service up: {h.get('model')}")
            if missing:
                bad(f"the detector has no class for {missing}")
        except DetectorError as exc:
            bad(str(exc))

print("Vision tools (cap.vision)")
v = cfg.cap.vision
if v.enabled and c.provider == "openrouter":
    ok(f"detect_obs_vlm / ask_vision on {v.model or c.model}, at most {v.max_calls_per_run} calls per run")
else:
    ok("off (cap.vision.enabled false, or cap.llm.provider is not openrouter)")

print("\n" + ("all good" if not problems else f"{len(problems)} problem(s)"))
sys.exit(1 if problems else 0)
