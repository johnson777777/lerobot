"""The tools the code-writing model can call, and their descriptions (the API doc).

As in CaP-X / PhysCaP, the model never sees this code: only each tool's name, signature and
docstring, rendered by `api_doc()`. The bodies forward to a `ToolHost` (the CaP controller), which
runs every robot action through the executor queue (logged, stoppable, gated like any skill).

Placeholders in docstrings (`{vla_sentences}`, `{max_forward_m}` ...) are filled when the doc is
rendered, from configs/categories.yaml and the `cap:` config, so the numbers the model reads are
the numbers the code enforces.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class ToolError(Exception):
    """A tool could not run (bad argument, no detector ...). The program may catch it."""


class ToolHost(Protocol):
    def call(self, name: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class ApproachTask:
    """What approach_and_pick / approach_and_place need: per category the exact VLA sentences and the
    stopping distances (configs/categories.yaml, configs/slots.yaml), and the approach geometry."""

    pick: dict[str, str]              # category -> pick sentence
    place: dict[str, str]             # category -> place sentence
    item_standoff: dict[str, float]   # category -> robot centre to item, m
    container_standoff: float         # robot centre to container, m
    blind_leg_m: float = 0.45         # longest last leg driven without looking (centre it from farther out)
    centre_deg: float = 2.0           # re-centre while |bearing| is above this
    search_step_deg: float = 40.0
    backup_m: float = 0.15
    max_forward_m: float = 1.0


class LekiwiTools:
    """Tools of the LeKiwi sorting task. Units: metres, degrees; + angle = counter-clockwise (left)."""

    NAMES = ("approach_and_pick", "approach_and_place", "move_forward", "rotate", "detect_obs", "detect_obs_vlm",
             "ask_vision", "inference_vla", "get_pose", "read_memory", "write_memory", "add_note")

    def __init__(self, host: ToolHost, task: ApproachTask | None = None) -> None:
        self._host = host
        self._task = task

    def functions(self) -> dict[str, Callable[..., Any]]:
        return {n: getattr(self, n) for n in self.NAMES}

    # ------------------------------------------------------------ pick / place
    def approach_and_pick(self, category: str) -> dict:
        """Find the nearest item of `category`, drive to it and grasp it with the VLA: the whole pick
        in one call. USE THIS for every pick (not move_forward + inference_vla by hand).

        Args:
            category: {categories}.

        What it does (with the tools below, so every step is checked and logged):
            1. detect_obs(); if no such item is in view, rotate in {search_step_deg:.0f}-degree steps
               (up to a full turn) until one is. Face the item's rough direction first to save time.
            2. Drive to within {blind_leg_m} m of the stopping distance and rotate to centre it there
               (the camera is blind closer than about {blind_m} m); back up when it is too close to be measured.
            3. move_forward to the stopping distance without looking, then inference_vla(pick sentence).

        Returns:
            {{"ok": bool,              # the item is now held
              "holding": bool,
              "target": dict | None,   # the last detection of the item it went for
              "refused": str | None,   # inference_vla refused (nothing grasped)
              "error": str | None,     # not found / lost / blocked (keep-in boundary) / grasp missed
              "log": [str]}}           # the steps taken
            On failure the robot stays where it stopped. Calling it again is a retry (it re-detects).
            Uses up to about 30 tool calls.
        """
        t = self._need_task()
        if category not in t.pick:
            raise ToolError(f"category must be one of {sorted(t.pick)}, not {category!r}")
        held = (self.read_memory().get("holding") or {}).get("category")
        if held is not None:
            return {"ok": False, "holding": True, "target": None, "error": None, "log": [],
                    "refused": f"already holding a {held} item: approach_and_place() first"}
        return self._approach_and_run("item", category, t.pick[category], t.item_standoff[category])

    def approach_and_place(self) -> dict:
        """Find the container of the item you hold, drive to it and place the item with the VLA: the whole
        place in one call. USE THIS for every place.

        Same steps and result as approach_and_pick() (target = the container; ok = the item was let go),
        with the container stopping distance. Face the container's rough direction (layout hints, or
        where you saw it) first to save time. Returns ok False at once if nothing is held.
        """
        t = self._need_task()
        held = (self.read_memory().get("holding") or {}).get("category")
        if held is None:
            return {"ok": False, "holding": False, "target": None, "refused": "nothing is held",
                    "error": None, "log": []}
        return self._approach_and_run("container", held, t.place[held], t.container_standoff)

    def _need_task(self) -> ApproachTask:
        if self._task is None:
            raise ToolError("approach tools are not configured")
        return self._task

    def _nearest(self, kind: str, category: str) -> dict | None:
        ds = [d for d in self.detect_obs() if d["kind"] == kind and d["category"] == category]
        return min(ds, key=lambda d: abs(d["bearing_deg"])) if ds else None

    def _approach_and_run(self, kind: str, category: str, sentence: str, standoff: float) -> dict:
        t = self._task
        assert t is not None
        log: list[str] = []
        what = f"{category} {kind}"

        def fail(error: str, d: dict | None) -> dict:
            log.append(f"FAILED: {error}")
            return {"ok": False, "holding": bool(self.read_memory().get("holding")), "target": d,
                    "refused": None, "error": error, "log": log}

        d = self._nearest(kind, category)
        turned = 0.0
        while d is None and turned < 360.0 - 1e-6:
            r = self.rotate(t.search_step_deg)
            turned += t.search_step_deg
            log.append(f"search: rotate {t.search_step_deg:+.0f}")
            if not r.get("ok"):
                return fail(f"rotate failed: {r.get('error')}", None)
            d = self._nearest(kind, category)
        if d is None:
            return fail(f"no {what} seen in a full turn", None)
        log.append(f"found {d['label']} at {d['bearing_deg']:+.1f} deg, {d['distance_m']} m")
        last, backups = d, 0
        for _ in range(10):
            if d is None or d.get("warning") or d.get("distance_m") is None:
                # lost (likely too close: blind zone) or distance doubtful (box cut off): back up, look again
                if backups >= 3:
                    return fail(f"lost the {what} (backed up {backups} times)", last)
                r = self.move_forward(-t.backup_m)
                backups += 1
                log.append(f"back up {t.backup_m} m ({'lost' if d is None else d.get('warning') or 'no distance'})")
                if not r.get("ok"):
                    return fail(f"back-up failed: {r.get('error')}", last)
            elif abs(d["bearing_deg"]) > t.centre_deg:
                r = self.rotate(d["bearing_deg"])
                log.append(f"centre: rotate {d['bearing_deg']:+.1f}")
                if not r.get("ok"):
                    return fail(f"rotate failed: {r.get('error')}", d)
            elif d["distance_m"] - standoff > t.blind_leg_m + 0.03:
                step = min(t.max_forward_m, d["distance_m"] - standoff - t.blind_leg_m + 0.03)
                r = self.move_forward(step)
                log.append(f"closer: forward {step:.2f} m")
                if not r.get("ok"):
                    return fail(f"move failed: {r.get('error')}", d)
            else:
                step = d["distance_m"] - standoff
                r = self.move_forward(step)
                log.append(f"last leg (blind): forward {step:.3f} m")
                if not r.get("ok"):
                    return fail(f"last leg failed: {r.get('error')}", d)
                v = self.inference_vla(sentence)
                log.append(f"inference_vla({sentence!r}): ok={v.get('ok')}")
                return {"ok": bool(v.get("ok")), "holding": bool(v.get("holding")), "target": d,
                        "refused": v.get("refused"), "error": v.get("error"), "log": log}
            if d is not None:
                last = d
            d = self._nearest(kind, category)
        return fail(f"could not line up with the {what}", last)

    # ------------------------------------------------------------------ motion
    def move_forward(self, distance_m: float) -> dict:
        """Drive straight along the robot's current heading, then stop. Blocks until done.

        Args:
            distance_m: metres. Positive = forward (at most {max_forward_m} m per call).
                Negative = back up (at most {max_backward_m} m per call: the robot cannot see behind it,
                so only back up along the way you came).

        Returns:
            {{"ok": bool, "moved_m": float, "pose": {{"x": m, "y": m, "heading_deg": deg}}, "error": str | None}}
            ok is False when the move was refused or stopped (for example at the keep-in boundary);
            nothing more happens in that case.

        Notes:
            The pose is odometry: it drifts (around 10 % of the distance on the real robot). Re-run
            detect_obs() after every move instead of trusting coordinates computed earlier.
        """
        return self._host.call("move_forward", distance_m=distance_m)

    def rotate(self, angle_deg: float) -> dict:
        """Turn in place. Blocks until done.

        Args:
            angle_deg: degrees, + = counter-clockwise (left), - = clockwise (right);
                at most {max_rotate_deg} degrees either way per call.

        Returns:
            {{"ok": bool, "pose": {{"x", "y", "heading_deg"}}, "error": str | None}}
        """
        return self._host.call("rotate", angle_deg=angle_deg)

    def get_pose(self) -> dict:
        """Current odometry pose: {{"x": m, "y": m, "heading_deg": deg}}. (0, 0, 0) = where the run started,
        x = the direction the robot faced at the start. Drifts; see move_forward()."""
        return self._host.call("get_pose")

    # -------------------------------------------------------------- perception
    def detect_obs(self, camera: str = "front") -> list:
        """Detect the task's objects in the current camera image.

        Args:
            camera: "front" (the only camera with distances for now).

        Returns:
            A list, one dict per object seen:
            {{"label": str,            # e.g. "screw", "blue marker", "green box"
              "category": str,         # "screws" | "markers" | "tools"; for a container: the category it takes
              "kind": str,             # "item" (to pick) | "container" (to place into)
              "bearing_deg": float,    # horizontal angle from the robot's heading, + = left
              "distance_m": float | None,  # robot centre -> object centre; None if it cannot be estimated
              "conf": float,           # 0..1
              "box": [u0, v0, u1, v1]}}   # image box, 0..1 of the image width / height
            Sorted by distance (nearest first).

        Notes:
            The camera sees about {hfov_deg} degrees wide. Small items (screws) are only detected from
            close by, and objects outside the view are not returned: an empty list does NOT mean the
            object is gone. Rotate (e.g. 30-40 degree steps) and detect again to search.
            BLIND ZONE: the camera cannot see the floor closer than about {blind_m} m from the robot
            centre, so at the stopping distance the target is NOT in the image. Approach recipe:
            detect the target from 0.4-0.6 m away, rotate to centre it (bearing near 0), detect
            again, then move_forward(distance_m - stopping distance) blind and call inference_vla
            right away. inference_vla remembers that last sighting and follows it with odometry.
            "warning" (str | None) in a result marks a doubtful distance (box cut off, size disagrees).
            Raises ToolError if no detector is available.
        """
        return self._host.call("detect_obs", camera=camera)

    def detect_obs_vlm(self, camera: str = "front") -> list:
        """Detect the task's objects with a large vision model instead of the fast detector.

        Same result format as detect_obs() (with camera="wrist": no bearing / distance, both None).
        SLOW (several seconds) and limited to {vision_max_calls} calls per run in total with
        ask_vision(): do NOT use it in loops or as the normal detector. Use it when detect_obs() keeps
        missing an object you expect to be in view, labels look wrong, or results disagree.
        Raises ToolError if no vision model is available or the limit is reached.
        """
        return self._host.call("detect_obs_vlm", camera=camera)

    def ask_vision(self, question: str, camera: str = "front") -> str:
        """Ask a large vision model a question about the current image; returns a short text answer.

        Args:
            question: e.g. "Is the screw still on the floor in front?", "Is the gripper holding a marker?",
                "Which object is closest to the green box?".
            camera: "front" or "wrist" (the wrist camera looks at the gripper).

        SLOW (several seconds) and shares the limit of {vision_max_calls} calls per run with
        detect_obs_vlm(). Use it to check situations the other tools cannot tell you about (did a
        grasp really hold the item, is something blocking the way); never for routine positioning.
        The answer is free text: do not parse numbers from it for driving.
        """
        return self._host.call("ask_vision", question=question, camera=camera)

    # ------------------------------------------------------------------- VLA
    def inference_vla(self, instruction: str) -> dict:
        """Run the learned grasping policy (VLA) for ONE pick or ONE place, then fold the arm for driving.

        Args:
            instruction: EXACTLY one of these sentences, copied verbatim (any other text is refused):
                {vla_sentences}

        Before it runs, this call checks, and refuses (nothing moves) if any check fails:
            - pick: the gripper is empty; place: an item is held, and the sentence's container is
              the held item's category.
            - The last detect_obs() sighting of the target (the item of that category for a pick,
              the container for a place), carried to the current pose by odometry, is within
              {bearing_tol_deg} degrees of bearing 0 and within {distance_tol_m} m of the stopping
              distance: {standoffs}. The sighting must be recent: at most {max_track_m} m driven and
              {max_track_deg} degrees turned since (otherwise back up and detect again).
            The arm is moved to its start pose for you before the policy runs, and folded after.

        Returns:
            {{"ok": bool,              # pick: the item is now held; place: the gripper let go
              "refused": str | None,   # why it did not run (nothing moved), else None
              "holding": bool,         # an item is in the gripper after the call
              "error": str | None}}    # the policy ran but failed
            A failed pick can be retried: re-detect, re-centre, call again.
        """
        return self._host.call("inference_vla", instruction=instruction)

    # ----------------------------------------------------------------- memory
    def read_memory(self) -> dict:
        """Everything remembered in this run (a copy):
            {{"progress": {{"placed": {{category: n}}, "total": {{category: n}}}},   # updated by the tools
              "holding": None | {{"category": str}},                               # updated by the tools
              "pose": {{...}}, "last_detections": [...],                           # updated by the tools
              "agent": {{key: value}},                                             # yours: write_memory()
              "notes": [str]}}                                                    # yours: add_note()
        Variables you define in one program are also kept for the next program."""
        return self._host.call("read_memory")

    def write_memory(self, key: str, value: object) -> None:
        """Store a JSON-serialisable value under memory["agent"][key] (overwrites). Use it for what you
        want to see in every later turn, e.g. where you last saw a container."""
        return self._host.call("write_memory", key=key, value=value)

    def add_note(self, text: str) -> None:
        """Append a short free-text note to memory["notes"] (kept for the whole run, shown every turn)."""
        return self._host.call("add_note", text=text)


def api_doc(fill: dict[str, Any]) -> str:
    """The API doc given to the model: `name(signature)` and the docstring of every tool, with the
    placeholders filled from `fill`."""
    lines: list[str] = []
    for name in LekiwiTools.NAMES:
        fn = getattr(LekiwiTools, name)
        sig = inspect.signature(fn, eval_str=True)   # plain `float`, not the string 'float'
        params = [p for p in sig.parameters.values() if p.name != "self"]
        sig = sig.replace(parameters=params)
        doc = (inspect.getdoc(fn) or "").format(**fill)
        lines.append(f"{name}{sig}")
        lines.extend(f"    {ln}" if ln else "" for ln in doc.splitlines())
        lines.append("")
    return "\n".join(lines).strip()
