"""Shared helpers for scripts/checks/. Paid checks call `paid_guard()` first and `report_cost()` last."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.cap.llm import OpenRouterLlm, build_llm  # noqa: E402
from lekiwi_control.core.config import load_config  # noqa: E402


def config():
    return load_config(ROOT / "configs" / "default.yaml")   # + configs/local.yaml (model, key file)


def paid_guard(args, what: str) -> None:
    if not args.yes:
        sys.exit(f"PAID: {what}. Re-run with --yes to spend the money.")


def openrouter(cfg, max_tokens: int | None = None, temperature: float | None = None) -> OpenRouterLlm:
    """The OpenRouter client from cap.llm (the key is read, never printed)."""
    c = cfg.cap.llm
    if c.provider != "openrouter":
        c = c.model_copy(update={"provider": "openrouter"})
    if max_tokens is not None or temperature is not None:
        c = c.model_copy(update={k: v for k, v in (("max_tokens", max_tokens), ("temperature", temperature)) if v is not None})
    llm = build_llm(c, ROOT)
    assert isinstance(llm, OpenRouterLlm)
    return llm


def report_cost(llm: OpenRouterLlm) -> None:
    toks = [(u.get("prompt_tokens"), u.get("completion_tokens"),
             (u.get("completion_tokens_details") or {}).get("reasoning_tokens")) for u in llm.usage]
    print(f"\n[{llm.model}] {len(llm.usage)} call(s), tokens (in, out, of which reasoning): {toks}, "
          f"cost US$ {llm.total_cost:.5f}")


def build_prompt(cfg, gt: dict | None = None) -> tuple[str, str]:
    """(system prompt, first user message) exactly as the CaP controller renders them, with the real camera's
    FOV and blind zone (cap.camera) and, if `gt` (a saved frame's ground truth) is given, its objects as the
    first observation's detections."""
    import math  # noqa: PLC0415

    from lekiwi_control.cap.geometry import CameraGeometry  # noqa: PLC0415
    from lekiwi_control.cap.prompts import CapPrompts, format_observation, task_fill  # noqa: PLC0415
    from lekiwi_control.navigation.slots import SlotTable  # noqa: PLC0415
    from lekiwi_control.perception.detections import CategoryMap  # noqa: PLC0415

    cats = CategoryMap.load(cfg.resolve(cfg.paths.categories))
    slots = SlotTable.load(cfg.resolve(cfg.paths.slots), cats)
    cam = CameraGeometry.from_config(cfg.cap.camera)
    limit = float(getattr(cfg.task, "time_limit_s", 600.0))
    fill = task_fill(slots, cats, cfg.cap, limit, math.degrees(2 * math.atan(cam.width / 2 / cam.fx)))
    near = cam.floor_point(cam.cx, cam.height - 1)
    fill["blind_m"] = f"{float(math.hypot(*near)):.2f}" if near is not None else "?"
    prompts = CapPrompts(cfg.resolve(cfg.cap.prompts_dir), cfg.cap.task)
    totals: dict[str, int] = {}
    for s in slots.items():
        totals[s.category] = totals.get(s.category, 0) + 1
    dets = [] if gt is None else [
        {"label": o["label"], "category": o["category"], "kind": o["kind"], "bearing_deg": round(o["bearing_deg"], 1),
         "distance_m": round(o["distance_m"], 3), "conf": 1.0, "box": o["box"], "warning": None}
        for o in gt["objects"] if o["box"]]
    obs = format_observation(limit, limit, {"x": 0.0, "y": 0.0, "heading_deg": 0.0}, None,
                             {"placed": {c: 0 for c in totals}, "total": totals}, dets, "(empty)")
    return prompts.system(fill), prompts.first_turn(obs)


def frame(name: str, camera: str = "front", frames: Path | None = None) -> tuple[bytes, dict]:
    """A saved sim frame (capture_sim_frames.py) as JPEG bytes + its ground truth."""
    d = frames or ROOT / "outputs" / "frames"
    if not (d / "index.json").exists():
        sys.exit(f"no frames in {d}: run scripts/checks/capture_sim_frames.py first (free)")
    return (d / f"{name}_{camera}.jpg").read_bytes(), json.loads((d / f"{name}.json").read_text())
