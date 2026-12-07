"""Loads the prompt files (configs/cap/prompts/, see its README) and fills their placeholders."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .tools import api_doc


class CapPrompts:
    def __init__(self, prompts_dir: Path, task: str) -> None:
        d = Path(prompts_dir)
        t = d / "tasks" / task
        if not t.is_dir():
            raise FileNotFoundError(f"no CaP task prompts in {t}")
        self.files = {name: (d / f"{name}.txt").read_text() for name in
                      ("system", "robot", "first_turn", "turn", "invalid_reply")}
        self.files["task"] = (t / "task.txt").read_text()
        self.files["coding_rules"] = (t / "coding_rules.txt").read_text()

    def system(self, fill: dict[str, Any]) -> str:
        task = self.files["task"].format(**fill).strip()
        rules = self.files["coding_rules"].format(**fill).strip()
        return self.files["system"].format(robot=self.files["robot"].strip(), task=task, coding_rules=rules,
                                           api_doc=api_doc(fill)).strip()

    def first_turn(self, observation: str) -> str:
        return self.files["first_turn"].format(observation=observation).strip()

    def turn(self, **kw: Any) -> str:
        return self.files["turn"].format(**kw).strip()

    def invalid_reply(self, problem: str, observation: str) -> str:
        return self.files["invalid_reply"].format(problem=problem, observation=observation).strip()


def format_observation(time_left_s: float, time_limit_s: float, pose: dict[str, float], holding: Any,
                       progress: dict[str, Any], detections: list[dict[str, Any]] | str, memory_text: str) -> str:
    """The observation block of every user message. `detections`: detect_obs() results, or why there are none."""
    if isinstance(detections, str):
        det_lines = f"  (no detections: {detections})"
    else:
        det_lines = "\n".join(
            f"  - {d['label']} ({d['category']}, {d['kind']}): bearing {d['bearing_deg']:+.1f} deg, "
            + (f"distance {d['distance_m']:.2f} m" if d.get("distance_m") is not None else "distance unknown")
            for d in detections) or "  (nothing detected)"
    prog = ", ".join(f"{c} {progress['placed'].get(c, 0)}/{n}" for c, n in progress["total"].items())
    return (f"Time left: {time_left_s:.0f} s of {time_limit_s:.0f} s.\n"
            f"Pose (odometry): x {pose['x']:+.2f} m, y {pose['y']:+.2f} m, heading {pose['heading_deg']:+.1f} deg.\n"
            f"Holding: {'a ' + holding['category'] + ' item' if holding else 'nothing'}.\n"
            f"Placed so far: {prog}.\n"
            f"Front camera detections now:\n{det_lines}\n"
            f"Your memory: {memory_text}")


def vla_sentences(categories: Any, counts: Any = None) -> dict[str, tuple[str, str]]:
    """{exact sentence: (pick | place, category)} from configs/categories.yaml; only the categories
    with items in `counts` when given (insertion order: pick, place per category)."""
    out: dict[str, tuple[str, str]] = {}
    for cat in categories.categories:
        if counts is not None and not counts.get(cat):
            continue
        for action in ("pick", "place"):
            s = categories.instruction(action, cat)
            if s:
                out[s] = (action, cat)
    return out


def task_fill(slots: Any, categories: Any, cap: Any, time_limit_s: float, hfov_deg: float) -> dict[str, Any]:
    """Placeholder values from the seat table, categories and config (the numbers the code enforces)."""
    items = slots.items()
    homes = [s for s in slots.seats if s.kind == "home"]
    counts = Counter(s.category for s in items)
    sentences = vla_sentences(categories, counts)
    standoff = {c: slots.standoff_by_category.get(c, slots.pick_standoff_m) for c in counts}
    hints: dict[str, list[str]] = {}
    for s in slots.seats:
        h = ((s.heading_deg + 180.0) % 360.0) - 180.0
        hints.setdefault(s.label if s.kind == "home" else f"{s.label} ({s.category})", []).append(f"{h:+.0f}")
    return {
        "n_items": len(items),
        "item_counts": ", ".join(f"{n} {c}" for c, n in counts.items()),
        "n_containers": len(homes),
        "container_list": ", ".join(f"{h.label} (takes {h.category})" for h in homes),
        "seat_hints": "\n".join(f"  - {k}: about {', '.join(v)} deg" for k, v in hints.items()),
        "time_limit_s": time_limit_s,
        "vla_sentences": "\n        ".join(f'"{s}"' for s in sentences),     # inside the API doc
        "vla_sentence_list": "\n".join(f'  - "{s}"' for s in sentences),   # in the task text
        "standoffs": "items: " + ", ".join(f"{c} {d:.2f} m" for c, d in standoff.items())
                     + f"; containers: {slots.place_standoff_m:.2f} m",
        "max_forward_m": cap.max_forward_m,
        "max_backward_m": cap.max_backward_m,
        "max_rotate_deg": cap.max_rotate_deg,
        "bearing_tol_deg": cap.guard.bearing_tol_deg,
        "distance_tol_m": cap.guard.distance_tol_m,
        "max_track_m": cap.guard.max_track_m,
        "vision_max_calls": cap.vision.max_calls_per_run,
        "max_track_deg": round(cap.guard.max_track_deg),
        "blind_m": "0.35",   # replaced by the controller from the camera geometry
        "hfov_deg": round(hfov_deg),
        "max_calls_per_turn": cap.max_calls_per_turn,
        "turn_timeout_s": cap.turn_timeout_s,
        "categories": " | ".join(f'"{c}"' for c in counts),
        "blind_leg_m": cap.approach_blind_leg_m,
        "search_step_deg": cap.approach_search_step_deg,
    }
