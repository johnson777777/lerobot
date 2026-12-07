"""Code-as-policy controller (docs/CAP.md): a language model writes one short Python program per
turn, calling the tools of cap/tools.py; the program runs, and what it printed, its errors, a
summary of its tool calls and a fresh observation (detections, memory, time left, camera images)
are the next turn's input. Reply format: CONTINUE + code, or FINISH (as CaP-X's multi-turn loop).

Every robot action a tool takes is one executor skill (`drive`, `turn`, `arm_pose`, `pick`,
`place`), exactly as the script controller's steps: logged, stoppable, gated by the backend.
The program runs in a worker thread; each tool call hands one coroutine to the event loop and
blocks until it is done. Stop / time limit abort the program at its next line or tool call.

The run ends (code-enforced) when every item is placed, at the time limit, at `cap.max_turns`,
or when the model replies FINISH.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..cap.llm import LlmClient, LlmError, parse_reply
from ..cap.memory import CapMemory
from ..cap.prompts import CapPrompts, format_observation, task_fill, vla_sentences
from ..cap.recorder import FrameRecorder
from ..cap.sandbox import ProgramAborted, Sandbox
from ..cap.tools import ApproachTask, LekiwiTools, ToolError
from ..cap.world import DummyCapWorld, oracle_detect
from ..core.config import TaskConfig
from ..core.errors import Conflict, InvalidInput
from ..core.schemas import MissionState
from ..cap.geometry import CameraGeometry
from .script_controller import ScriptController, _MissionOver, _skill_report


class CapController(ScriptController):
    SOURCE = "cap_controller"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cap: Any = None                    # core.config.CapConfig (set by the runtime)
        self.root: Path = Path(".")
        self.llm_factory: Callable[[], LlmClient] | None = None
        self.world_factory: Callable[[str], Any] | None = None   # environment -> ground-truth world or None
        self.frame_source: Callable[[str], Any] | None = None    # camera -> RGB frame or None
        self.vision_factory: Callable[[], Any] | None = None     # -> vision LlmClient or None
        self.frame_timed: Callable[[str], Any] | None = None     # camera -> (frame, t) or None
        self.clock: Callable[[], float] = time.monotonic           # the clock of those t
        self.detector: Any = None                                 # cap.detector_client.DetectorClient (source service)
        self._motion_seq = 0                                      # +1 after every queued robot step
        self._motion_end_t = float("-inf")
        self._det_cache: tuple[int, list[dict[str, Any]]] | None = None
        self.vision: Any = None
        self._vision_calls = 0
        self.jpeg: Any = None                                    # encoder(frame, quality, max_width) -> bytes
        self.camera: CameraGeometry | None = None
        self._sightings: list[dict[str, Any]] = []   # detections in the odometry frame (inference_vla check)
        self._path_m = 0.0                            # driven so far (odometry), for sighting freshness
        self._turned_deg = 0.0
        self.world: Any = None
        self.memory: CapMemory | None = None
        self.sandbox: Sandbox | None = None
        self.llm: LlmClient | None = None
        self.turn = 0
        self.transcript: list[dict[str, Any]] = []   # per turn: reply, code, stdout, stderr, calls (tests, log)
        self._loop_ref: asyncio.AbstractEventLoop | None = None
        self._calls: list[dict[str, Any]] = []
        self._held: tuple[str, str] | None = None    # (item id, category)
        self._sentences: dict[str, tuple[str, str]] = {}
        self._dets: list[dict[str, Any]] = []
        self._rng = random.Random(0)
        self._log_path: Path | None = None
        self._recorder: FrameRecorder | None = None

    # ------------------------------------------------------------------ control
    def start(self, mission_id: str, competition: bool | None = None) -> MissionState:
        spec = self.missions.get(mission_id)
        if spec is None:
            raise InvalidInput(f"unknown mission {mission_id!r}")
        if self.active:
            raise Conflict("a mission is already running")
        if self.cap is None or self.llm_factory is None:
            raise Conflict("CaP controller not configured")
        try:
            self.cfg = TaskConfig.model_validate({**self.settings.model_dump(), **spec.settings})
        except ValueError as exc:
            raise InvalidInput(f"mission {mission_id}: bad settings: {exc}") from exc
        if self.slots is None or not self.slots.items():
            raise Conflict("no seat table with item seats (paths.slots)")
        try:
            self.llm = self.llm_factory()
            self.vision = self.vision_factory() if self.vision_factory is not None and self.cap.vision.enabled else None
            self._vision_calls = 0
            dc = self.cap.detector
            if dc.source == "service" and dc.url:
                from ..cap.detector_client import DetectorClient  # noqa: PLC0415

                self.detector = DetectorClient(dc.url, dc.timeout_s)
            else:
                self.detector = None
            self._motion_seq, self._motion_end_t, self._det_cache = 0, float("-inf"), None
        except (LlmError, OSError, ValueError) as exc:
            raise Conflict(f"CaP: no language model: {exc}") from exc
        self.s = self._session_factory()
        comp = self.cfg.competition_mode if competition is None else competition
        verifier, verification = None, "human Pass/Fail per step"
        if comp:
            verifier, verification = self.s.verifier, "automatic (sim ground truth)"
            if verifier is None:
                verifier, verification = _skill_report, "skill report (no ground truth)"
        self.run_id = f"{mission_id}-{uuid.uuid4().hex[:6]}"
        self.stats = {"node": "START", "turn": 0, "sorted": 0, "picks": 0, "places": 0, "refusals": 0,
                      "tool_calls": 0, "program_errors": 0, "llm": self.llm.name, "competition": comp,
                      "verification": verification, "time_limit_s": self.cfg.time_limit_s, "elapsed_s": 0.0,
                      "end_reason": None, "run_id": self.run_id}
        self.mission = MissionState(mission_id=mission_id)
        self.mission.details = self.stats
        self.executor.auto_verifier = verifier
        self._t0 = self.s.clock()
        self.bus.log("info", "controller", f"CaP mission {mission_id} started ({self.llm.name}; {verification}; "
                     f"time limit {self.cfg.time_limit_s:.0f} s)")
        self._task = asyncio.get_running_loop().create_task(self._loop())
        self.bus.changed()
        return self.mission

    def stop(self, reason: str = "stopped") -> None:
        if self.sandbox is not None:
            self.sandbox.abort(f"mission stopped: {reason}")
        super().stop(reason)

    def _end(self, state: str, message: str, reason: str) -> None:
        if self.sandbox is not None:
            self.sandbox.abort(f"mission over: {reason}")
        if self._recorder is not None:
            self._recorder.stop()
            self._recorder = None
        if self._log_path is not None:   # before the state changes: readers waiting on it see a complete log
            self._write_log({"kind": "end", "state": state, "message": message, "reason": reason,
                             "stats": {**self.stats, "end_reason": reason}})
            self._log_path = None
        super()._end(state, message, reason)

    # --------------------------------------------------------------------- loop
    async def _route(self) -> None:
        assert self.s is not None and self.llm is not None
        cap = self.cap
        self._loop_ref = asyncio.get_running_loop()
        env = self.s.environment
        self.world = DummyCapWorld(self.slots, self.circle.start_heading_deg) if env == "dummy" else (
            self.world_factory(env) if self.world_factory else None)
        # sim: the MuJoCo camera; dummy: cap.camera (the real camera's measured values)
        geo = getattr(self.world, "camera_geometry", None)
        self.camera = geo() if geo is not None else CameraGeometry.from_config(cap.camera)
        self._sightings, self._path_m, self._turned_deg = [], 0.0, 0.0
        self._rng = random.Random(cap.oracle.seed)
        totals: dict[str, int] = {}
        for s in self.slots.items():
            totals[s.category] = totals.get(s.category, 0) + 1
        self.memory = CapMemory(totals)
        self._sentences = vla_sentences(self.categories, totals)
        self._held, self._dets, self.turn, self.transcript = None, [], 0, []
        approach = ApproachTask(
            pick={c: s for s, (a, c) in self._sentences.items() if a == "pick"},
            place={c: s for s, (a, c) in self._sentences.items() if a == "place"},
            item_standoff={c: self.slots.standoff_by_category.get(c, self.slots.pick_standoff_m) for c in totals},
            container_standoff=self.slots.place_standoff_m, blind_leg_m=cap.approach_blind_leg_m,
            search_step_deg=cap.approach_search_step_deg, max_forward_m=cap.max_forward_m)
        self.sandbox = Sandbox(LekiwiTools(self, approach).functions(), {"ToolError": ToolError})   # programs may catch it
        prompts = CapPrompts(self.root / cap.prompts_dir if not Path(cap.prompts_dir).is_absolute()
                             else Path(cap.prompts_dir), cap.task)
        cam = self.camera
        fill = task_fill(self.slots, self.categories, cap, self.cfg.time_limit_s,
                         math.degrees(2 * math.atan(cam.width / 2 / cam.fx)))
        near = cam.floor_point(cam.cx, cam.height - 1)
        fill["blind_m"] = f"{float(math.hypot(*near)):.2f}" if near is not None else "?"
        system = prompts.system(fill)
        self._open_log(system)
        # as the script controller: at rest the gripper fills much of the front image (paraflex_sim/nav_box.py)
        await self._arm("carry", "close", "start: fold the arm so the front camera sees the table")
        history: list[dict[str, Any]] = []
        user = self._user(prompts.first_turn(await self._observation_text()), await self._images())
        for turn in range(1, cap.max_turns + 1):
            if self.memory.all_placed():
                break
            if self._time_up():
                await self._time_limit()
            self.turn = turn
            self.stats["turn"] = turn
            self.stats["node"] = f"TURN {turn}: model"
            self.bus.changed()
            keep = history[-2 * cap.history_turns:]
            messages = [{"role": "system", "content": system}, *keep, user]
            t_model = self._elapsed()
            try:
                reply_text = await asyncio.to_thread(self.llm.complete, messages)
            except LlmError as exc:
                self.stats["error"] = str(exc)[:1000]
                self._write_log({"kind": "llm_error", "turn": turn, "error": str(exc)})
                self._end("failed", f"language model error: {exc}", "llm_error")
                await self._halt("CaP: language model error")
                return
            self._check_running()
            costs = [c for c in (getattr(self.llm, "total_cost", None), getattr(self.vision, "total_cost", None)) if c is not None]
            self.stats["cost_usd"] = round(sum(costs), 6) if costs else None   # operator only; never in the prompt
            reply = parse_reply(reply_text)
            history += [_text_only(user), {"role": "assistant", "content": reply_text}]
            entry: dict[str, Any] = {"turn": turn, "reply": reply_text, "decision": reply.decision,
                                     "cost_usd": self.stats["cost_usd"], "t_model": t_model,
                                     "t_reply": self._elapsed()}
            self.transcript.append(entry)
            self.bus.decision({"ts": time.time(), "mission_id": self.mission.mission_id, "node": f"TURN {turn}",
                               "action_id": "cap_program", "rationale": reply.decision,
                               "parameters": {"code": reply.code}})
            if reply.decision == "finish":
                self._write_log({"kind": "turn", **entry})
                self._finish_run("the model replied FINISH", "model_finish")
                return
            if reply.decision == "invalid":
                self._write_log({"kind": "turn", **entry, "problem": reply.problem})
                user = self._user(prompts.invalid_reply(reply.problem or "invalid reply",
                                                        await self._observation_text()), await self._images())
                continue
            self.stats["node"] = f"TURN {turn}: program"
            self.bus.changed()
            self._calls = []
            assert reply.code is not None
            stdout, stderr = await asyncio.to_thread(self.sandbox.run, reply.code, f"<turn {turn}>",
                                                     cap.turn_timeout_s)
            self._check_running()
            if stderr:
                self.stats["program_errors"] += 1
            entry.update(code=reply.code, stdout=stdout, stderr=stderr, calls=list(self._calls))
            self._write_log({"kind": "turn", **entry})
            self.bus.log("info" if not stderr else "warn", "controller",
                         f"CaP turn {turn}: {len(self._calls)} tool calls" + (f"; error: {stderr.strip().splitlines()[-1]}"
                                                                             if stderr else ""))
            if self.memory.all_placed():
                break
            user = self._user(prompts.turn(turn=turn, stdout=_clip(stdout, 3000) or "(nothing printed)",
                                           stderr=_clip(stderr, 2000) or "(none)", n_calls=len(self._calls),
                                           tool_log=_tool_log(self._calls),
                                           observation=await self._observation_text()), await self._images())
        else:
            self._finish_run(f"turn limit ({cap.max_turns}) reached", "max_turns")
            return
        self._finish_run("every item placed", "all_sorted")

    def _check_running(self) -> None:
        if self.mission is None or self.mission.state != "running":
            raise _MissionOver

    def _finish_run(self, why: str, reason: str) -> None:
        p = self.memory.data["progress"] if self.memory else {}
        placed = sum(p.get("placed", {}).values()) if p else 0
        total = sum(p.get("total", {}).values()) if p else 0
        self._end("completed", f"{why}: {placed}/{total} placed in {self.turn} turns", reason)

    # ------------------------------------------------------------ observation
    def _pose(self) -> dict[str, float]:
        if isinstance(self.world, DummyCapWorld):
            x, y, yaw = self.world.pose()
        else:
            assert self.s is not None
            o = self.s.view.latest().odom
            x, y, yaw = o.x, o.y, o.yaw
        return {"x": round(x, 3), "y": round(y, 3), "heading_deg": round(math.degrees(yaw), 1)}

    async def _step(self, *args: Any, **kwargs: Any) -> Any:
        """Every robot step (drive, turn, arm, VLA) goes through here: mark the motion for frame freshness."""
        try:
            return await super()._step(*args, **kwargs)
        finally:
            self._motion_seq += 1
            self._motion_end_t = self.clock()

    async def _fresh_frame(self, camera: str) -> Any:
        """The first frame taken at least cap.detector.settle_s after the last motion ended (robot at rest)."""
        dc = self.cap.detector
        need = self._motion_end_t + dc.settle_s
        deadline = time.monotonic() + dc.frame_timeout_s
        while True:
            got = self.frame_timed(camera) if self.frame_timed is not None else None
            if got is not None and got[1] >= need:
                return got[0]
            if time.monotonic() > deadline:
                raise ToolError(f"no fresh {camera} camera frame after the last motion (camera stalled?)")
            await asyncio.sleep(0.05)

    async def _detect_service(self) -> list[dict[str, Any]]:
        from ..cap.detector_client import DetectorError  # noqa: PLC0415
        from ..cap.geometry import estimate  # noqa: PLC0415

        if self.detector is None:
            raise ToolError("detector service not configured (cap.detector.url in configs/local.yaml)")
        if self._det_cache is not None and self._det_cache[0] == self._motion_seq:
            return [dict(d) for d in self._det_cache[1]]   # nothing moved since: same answer, no new call
        seq = self._motion_seq
        frame = await self._fresh_frame("front")
        jpeg = await asyncio.to_thread(self.jpeg, frame, 90, None)
        dc = self.cap.detector
        try:
            out = await asyncio.to_thread(self.detector.detect, jpeg, dc.conf)
        except DetectorError as exc:
            raise ToolError(str(exc)) from exc
        self.stats["detector_ms"] = out.get("ms")
        info: dict[str, tuple[str, str]] = {}
        for s in self.slots.seats:
            info.setdefault(s.label, (s.category, "container" if s.kind == "home" else "item"))
        raw = sorted((d for d in out["dets"] if d.get("label") in info), key=lambda d: -float(d["conf"]))
        keep: list[dict[str, Any]] = []
        for d in raw:   # overlapping boxes with different labels: one object, keep the most confident label
            if all(_iou(d["box"], k["box"]) < dc.xnms_iou for k in keep):
                keep.append(d)
        dets = []
        for d in keep:
            category, kind = info[d["label"]]
            r = (self.cap.oracle.container_size if kind == "container"
                 else self.cap.oracle.size_by_category.get(category, (0.01, 0.02)))[0]
            e = estimate(tuple(d["box"]), self.camera, _size_for_check(kind, r))
            dets.append({"label": d["label"], "category": category, "kind": kind, "bearing_deg": e.bearing_deg,
                         "distance_m": e.distance_m, "conf": round(float(d["conf"]), 3),
                         "box": [round(float(v), 3) for v in d["box"]], "warning": e.flag})
        dets.sort(key=lambda d: d["distance_m"] if d["distance_m"] is not None else 99.0)
        self._det_cache = (seq, [dict(d) for d in dets])
        return dets

    async def _detect(self) -> list[dict[str, Any]]:
        if self.cap.detector.source == "service":
            self._dets = await self._detect_service()
        else:
            if self.world is None:
                raise ToolError(f"no detector in environment {self.s.environment if self.s else '?'} "
                                "(set cap.detector.source: service)")
            self._dets = oracle_detect(self.world.visible_objects(), self.camera, self.cap.oracle, self._rng)
        self._remember(self._dets)
        public = [{k: v for k, v in d.items() if not k.startswith("_")} for d in self._dets]
        assert self.memory is not None
        self.memory.data["last_detections"] = public
        return public

    async def _observation_text(self) -> str:
        assert self.memory is not None
        pose = self._pose()
        self.memory.data["pose"] = pose
        left = max(0.0, self.cfg.time_limit_s - (self._now() - self._t0))
        try:
            dets: list[dict[str, Any]] | str = await self._detect()
        except ToolError as exc:
            dets = str(exc)
        return format_observation(left, self.cfg.time_limit_s, pose, self.memory.data["holding"],
                                  self.memory.data["progress"], dets, self.memory.agent_text())

    async def _images(self) -> list[dict[str, Any]]:
        if not self.cap.send_images or self.frame_source is None or self.jpeg is None:
            return []
        parts = []
        for cam in ("front", "wrist"):
            frame = self.frame_source(cam)
            if frame is None:
                continue
            data = self.jpeg(frame, 80, self.cap.image_max_width)
            parts += [{"type": "text", "text": f"{cam} camera now:"},
                      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}]
        return parts

    @staticmethod
    def _user(text: str, images: list[dict[str, Any]]) -> dict[str, Any]:
        if not images:
            return {"role": "user", "content": text}
        return {"role": "user", "content": [{"type": "text", "text": text}, *images]}

    # ------------------------------------------------------------------ tools
    def call(self, name: str, **kwargs: Any) -> Any:
        """ToolHost.call, from the program's worker thread."""
        sb = self.sandbox
        assert sb is not None and self._loop_ref is not None
        sb.check()
        if len(self._calls) >= self.cap.max_calls_per_turn:
            sb.abort(f"tool call limit ({self.cap.max_calls_per_turn} per program) reached")
            sb.check()
        rec: dict[str, Any] = {"tool": name, "args": kwargs, "t0": self._elapsed()}
        self._calls.append(rec)
        self.stats["tool_calls"] += 1
        fut = asyncio.run_coroutine_threadsafe(self._tool(name, kwargs), self._loop_ref)
        try:
            result = fut.result()
        except _MissionOver:
            sb.abort("mission over")
            raise ProgramAborted("mission over") from None
        except ToolError as exc:
            rec["error"], rec["t1"] = str(exc), self._elapsed()
            raise
        rec["result"], rec["t1"] = result, self._elapsed()
        return result

    async def _tool(self, name: str, kw: dict[str, Any]) -> Any:
        assert self.memory is not None
        if name == "get_pose":
            return self._pose()
        if name == "read_memory":
            self.memory.data["pose"] = self._pose()
            return self.memory.view()
        if name == "write_memory":
            self.memory.write(kw["key"], kw["value"])
            return None
        if name == "add_note":
            self.memory.note(kw["text"])
            return None
        if name == "detect_obs":
            if kw.get("camera", "front") != "front":
                raise ToolError("only camera='front' has detections for now")
            return await self._detect()
        if name == "detect_obs_vlm":
            return await self._vlm_detect(str(kw.get("camera", "front")))
        if name == "ask_vision":
            return await self._ask_vision(str(kw.get("question", "")), str(kw.get("camera", "front")))
        if name == "move_forward":
            return await self._move(_number(kw["distance_m"], "distance_m"))
        if name == "rotate":
            return await self._rotate(_number(kw["angle_deg"], "angle_deg"))
        if name == "inference_vla":
            return await self._vla(kw["instruction"])
        raise ToolError(f"unknown tool {name!r}")

    async def _move(self, d: float) -> dict[str, Any]:
        cap = self.cap
        before = self._pose()
        if d > cap.max_forward_m or d < -cap.max_backward_m:
            return {"ok": False, "moved_m": 0.0, "pose": before,
                    "error": f"refused: distance_m must be between {-cap.max_backward_m} and {cap.max_forward_m}"}
        if abs(d) < 1e-4:
            return {"ok": True, "moved_m": 0.0, "pose": before, "error": None}
        item = await self._step(f"TURN {self.turn}: move", "drive", {"distance_m": round(d, 4)},
                                f"move_forward({d:.3f})")
        ok = item.status == "SUCCEEDED"
        if ok and isinstance(self.world, DummyCapWorld):
            self.world.drive(d)
        after = self._pose()
        h = math.radians(before["heading_deg"])
        moved = (after["x"] - before["x"]) * math.cos(h) + (after["y"] - before["y"]) * math.sin(h)
        self._path_m += math.hypot(after["x"] - before["x"], after["y"] - before["y"])
        return {"ok": ok, "moved_m": round(moved, 3), "pose": after, "error": None if ok else _err(item)}

    async def _rotate(self, a: float) -> dict[str, Any]:
        cap = self.cap
        if abs(a) > cap.max_rotate_deg:
            return {"ok": False, "pose": self._pose(),
                    "error": f"refused: angle_deg must be within +-{cap.max_rotate_deg}"}
        if abs(a) < 1e-3:
            return {"ok": True, "pose": self._pose(), "error": None}
        before = self._pose()["heading_deg"]
        item = await self._step(f"TURN {self.turn}: rotate", "turn", {"angle_deg": round(a, 2)}, f"rotate({a:.1f})")
        ok = item.status == "SUCCEEDED"
        if ok and isinstance(self.world, DummyCapWorld):
            self.world.turn(a)
        self._turned_deg += abs((self._pose()["heading_deg"] - before + 180.0) % 360.0 - 180.0)
        return {"ok": ok, "pose": self._pose(), "error": None if ok else _err(item)}

    def _refuse(self, why: str) -> dict[str, Any]:
        self.stats["refusals"] += 1
        self.bus.log("info", "controller", f"CaP inference_vla refused: {why}")
        return {"ok": False, "refused": why, "holding": self._held is not None, "error": None}

    async def _vla(self, instruction: Any) -> dict[str, Any]:
        assert self.memory is not None
        sentence = instruction if isinstance(instruction, str) else ""
        if sentence not in self._sentences:
            return self._refuse(f"{instruction!r} is not one of the sentences: {list(self._sentences)}")
        action, category = self._sentences[sentence]
        if action == "pick" and self._held is not None:
            return self._refuse(f"already holding a {self._held[1]} item: place it first")
        if action == "place":
            if self._held is None:
                return self._refuse("not holding anything")
            if self._held[1] != category:
                return self._refuse(f"holding a {self._held[1]} item, but this sentence places {category}")
        kind = "item" if action == "pick" else "container"
        want = (self.slots.standoff_by_category.get(category, self.slots.pick_standoff_m) if kind == "item"
                else self.slots.place_standoff_m)
        try:
            await self._detect()
        except ToolError as exc:
            return self._refuse(f"cannot check the target: {exc}")
        g = self.cap.guard
        # The target is usually below the image at the stopping distance (front camera blind under ~0.35 m):
        # check the newest sightings, carried to the current pose by odometry. TODO (team 2026-12-07): add a
        # wrist-camera confirmation (arm home, detect on the wrist image) before the VLA runs.
        cands = self._tracked(kind, category)
        if not cands:
            return self._refuse(f"no recent sighting of a {category} {kind}: detect it from 0.4-0.6 m away "
                                f"(at most {g.max_track_m} m driven and {g.max_track_deg:.0f} deg turned since)")
        best = min(cands, key=lambda d: abs(d["bearing_deg"]))
        if abs(best["bearing_deg"]) > g.bearing_tol_deg or abs(best["distance_m"] - want) > g.distance_tol_m:
            return self._refuse(f"{best['label']} at bearing {best['bearing_deg']:+.1f} deg, {best['distance_m']:.3f} m "
                                f"(last seen, tracked by odometry); need bearing within +-{g.bearing_tol_deg} deg and "
                                f"distance {want:.3f} +-{g.distance_tol_m} m (move {best['distance_m'] - want:+.3f} m)")
        if action == "pick":
            item_id = best.get("_gt") or self._sim_object_id(best, kind, category) or f"{category}-{self.stats['picks'] + 1}"
            await self._arm("home", "pose", f"before the pick: arm to the VLA start pose")
            self.stats["picks"] += 1
            r = await self._step(f"TURN {self.turn}: pick", "pick", {"item_id": item_id, "category": category},
                                 f"VLA: {sentence}")
            ok = r.status == "SUCCEEDED"
            await self._arm("carry", "hold", "after the pick: fold the arm, keep the grip")
            if ok:
                self._held = (item_id, category)
                self.memory.data["holding"] = {"category": category}
                if isinstance(self.world, DummyCapWorld):
                    self.world.pick(item_id)
            self._rollout("pick", item_id, category, r)
            return {"ok": ok, "refused": None, "holding": ok, "error": None if ok else _err(r)}
        assert self._held is not None
        item_id = self._held[0]
        await self._arm("home", "hold", "before the place: arm to the VLA start pose, keep the grip")
        self.stats["places"] += 1
        r = await self._step(f"TURN {self.turn}: place", "place", {"item_id": item_id, "station": category},
                             f"VLA: {sentence}")
        ok = r.status == "SUCCEEDED"
        await self._arm("carry", "close" if ok else "hold", "after the place: fold the arm")
        if ok:
            self._held = None
            self.memory.data["holding"] = None
            self.memory.placed(category)
            self.stats["sorted"] += 1
            if isinstance(self.world, DummyCapWorld):
                self.world.place(best.get("_gt") or "")
        self._rollout("place", item_id, category, r)
        return {"ok": ok, "refused": None, "holding": self._held is not None, "error": None if ok else _err(r)}

    # ---------------------------------------------------------------- vision
    def _vision_jpeg(self, camera: str) -> bytes:
        if camera not in ("front", "wrist"):
            raise ToolError("camera must be 'front' or 'wrist'")
        if self.vision is None:
            raise ToolError("no vision model configured (cap.vision / cap.llm)")
        if self._vision_calls >= self.cap.vision.max_calls_per_run:
            raise ToolError(f"vision call limit reached ({self.cap.vision.max_calls_per_run} per run): use detect_obs()")
        frame = self.frame_source(camera) if self.frame_source is not None else None
        if frame is None or self.jpeg is None:
            raise ToolError(f"no {camera} camera image in this environment")
        self._vision_calls += 1
        self.stats["vision_calls"] = self._vision_calls
        return self.jpeg(frame, 90, self.cap.vision.image_max_width)

    async def _vlm_detect(self, camera: str) -> list[dict[str, Any]]:
        from ..cap.geometry import estimate  # noqa: PLC0415
        from ..cap.llm import LlmError  # noqa: PLC0415
        from ..cap.vision import vlm_detect  # noqa: PLC0415

        jpeg = self._vision_jpeg(camera)
        info: dict[str, tuple[str, str]] = {}
        for s in self.slots.seats:
            info.setdefault(s.label, (s.category, "container" if s.kind == "home" else "item"))
        try:
            raw = await asyncio.to_thread(vlm_detect, self.vision, jpeg, list(info))
        except LlmError as exc:
            raise ToolError(f"vision model failed: {exc}") from exc
        out = []
        for d in raw:
            category, kind = info[d["label"]]
            rec = {"label": d["label"], "category": category, "kind": kind, "bearing_deg": None, "distance_m": None,
                   "conf": d["conf"], "box": d["box"], "warning": None}
            if camera == "front" and self.camera is not None:
                r = (self.cap.oracle.container_size if kind == "container"
                     else self.cap.oracle.size_by_category.get(category, (0.01, 0.02)))[0]
                e = estimate(tuple(d["box"]), self.camera, _size_for_check(kind, r))
                rec.update(bearing_deg=e.bearing_deg, distance_m=e.distance_m, warning=e.flag)
            out.append(rec)
        out.sort(key=lambda d: d["distance_m"] if d["distance_m"] is not None else 99.0)
        if camera == "front":
            self._remember(out)
        return out

    async def _ask_vision(self, question: str, camera: str) -> str:
        from ..cap.llm import LlmError  # noqa: PLC0415
        from ..cap.vision import ask_vision  # noqa: PLC0415

        if not question.strip():
            raise ToolError("question must be a non-empty string")
        jpeg = self._vision_jpeg(camera)
        try:
            return await asyncio.to_thread(ask_vision, self.vision, jpeg, question[:500], camera)
        except LlmError as exc:
            raise ToolError(f"vision model failed: {exc}") from exc

    def _sim_object_id(self, sighting: dict[str, Any], kind: str, category: str) -> str | None:
        """SIM ONLY: the mock VLA attaches a named object; a real detector's sighting has no name, so take the
        ground-truth object of this kind/category nearest to where the sighting points. None off-sim."""
        if self.world is None or isinstance(self.world, DummyCapWorld) or sighting.get("distance_m") is None:
            return None
        b = math.radians(sighting["bearing_deg"])
        sx, sy = sighting["distance_m"] * math.cos(b), sighting["distance_m"] * math.sin(b)
        objs = [o for o in self.world.visible_objects() if o.kind == kind and o.category == category]
        if not objs:
            return None
        o = min(objs, key=lambda o: math.hypot(o.x - sx, o.y - sy))
        return o.id if math.hypot(o.x - sx, o.y - sy) < 0.15 else None

    def _remember(self, dets: list[dict[str, Any]]) -> None:
        """Store detections in the odometry frame; a new sighting replaces older ones of the same object."""
        p = self._pose()
        h = math.radians(p["heading_deg"])
        for d in dets:
            # a box cut off at the image bottom overestimates the distance: keep the older, whole sighting
            if d.get("distance_m") is None or (d.get("warning") or "").startswith("box cut off"):
                continue
            b = h + math.radians(d["bearing_deg"])
            wx, wy = p["x"] + d["distance_m"] * math.cos(b), p["y"] + d["distance_m"] * math.sin(b)
            self._sightings = [s for s in self._sightings if not (
                s["kind"] == d["kind"] and s["category"] == d["category"] and math.hypot(s["x"] - wx, s["y"] - wy) < 0.08)]
            self._sightings.append({"kind": d["kind"], "category": d["category"], "label": d["label"],
                                    "x": wx, "y": wy, "_gt": d.get("_gt"), "path_m": self._path_m,
                                    "turned_deg": self._turned_deg})

    def _tracked(self, kind: str, category: str) -> list[dict[str, Any]]:
        """Recent sightings of kind/category, as bearing and distance from the current pose."""
        g = self.cap.guard
        p = self._pose()
        h = math.radians(p["heading_deg"])
        out = []
        for s in self._sightings:
            if s["kind"] != kind or s["category"] != category:
                continue
            if self._path_m - s["path_m"] > g.max_track_m or self._turned_deg - s["turned_deg"] > g.max_track_deg:
                continue
            dx, dy = s["x"] - p["x"], s["y"] - p["y"]
            bearing = (math.degrees(math.atan2(dy, dx) - h) + 180.0) % 360.0 - 180.0
            out.append({"label": s["label"], "bearing_deg": bearing, "distance_m": math.hypot(dx, dy), "_gt": s["_gt"]})
        return out

    def _rollout(self, kind: str, item_id: str, category: str, item: Any) -> None:
        assert self.s is not None and self.mission is not None
        r = item.result
        out = (r.outputs if r else {}) or {}
        v = r.verification if r else None
        self.rollouts.write({
            "kind": kind, "controller": "cap", "run_id": self.run_id, "mission_id": self.mission.mission_id,
            "turn": self.turn, "item_id": item_id, "category": category, "status": item.status,
            "error": r.error if r else None, "instruction": out.get("instruction"), "gripper": out.get("gripper"),
            "verification": None if v is None else {"method": v.method, "status": v.status, "notes": v.notes},
            "environment": self.s.environment, "elapsed_s": round(self._now() - self._t0, 2),
            "physical_evidence": self.s.environment == "real" and not out.get("mock", False),
        })

    # -------------------------------------------------------------------- log
    def _open_log(self, system: str) -> None:
        self._log_path = None
        if self.cap.log_dir is None:
            return
        d = self.cap.log_dir if Path(self.cap.log_dir).is_absolute() else self.root / self.cap.log_dir
        d.mkdir(parents=True, exist_ok=True)
        self._log_path = d / f"{self.run_id}.jsonl"
        self._write_log({"kind": "start", "run_id": self.run_id, "llm": self.llm.name if self.llm else None,
                         "environment": self.s.environment if self.s else None, "system": system,
                         "time_limit_s": self.cfg.time_limit_s})
        rc = self.cap.record
        if rc.fps > 0 and self.frame_source is not None and self.jpeg is not None:
            self._recorder = FrameRecorder(d / self.run_id, rc.cameras, rc.fps, self.frame_source, self.jpeg,
                                           self._elapsed, rc.max_width, rc.quality)
            self._recorder.start()

    def _elapsed(self) -> float:
        """Seconds since the run started (the clock of "elapsed_s", tool-call times and recorded frames)."""
        return round(self._now() - self._t0, 3)

    def _write_log(self, entry: dict[str, Any]) -> None:
        if self._log_path is None:
            return
        entry = {"ts": time.time(), "elapsed_s": round(self._now() - self._t0, 2), **entry}
        with self._log_path.open("a") as f:
            f.write(json.dumps(entry, default=str) + "\n")


def _number(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ToolError(f"{name} must be a finite number, got {v!r}")
    return float(v)


def _iou(a: Any, b: Any) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _size_for_check(kind: str, radius: float) -> tuple[float, float]:
    """(width, depth) for cap.geometry.estimate. Width 0 = no size check. Items (markers, tools, screws) are
    long and lie in any orientation, so their box width says nothing about distance; for containers the
    size check needs measured widths, and cap.oracle's sizes are stand-ins (a sim run with the YOLO
    service flagged every white-bin sighting). Off until real sizes are configured; depth (half of it is
    added to the floor-projected distance) still comes from cap.oracle."""
    return (0.0, 2 * radius)


def _err(item: Any) -> str:
    return (item.result.error if item.result and item.result.error else None) or item.message or item.status


def _clip(text: str, n: int) -> str:
    text = (text or "").rstrip()
    return text if len(text) <= n else text[: n // 2] + f"\n... ({len(text) - n} characters cut) ...\n" + text[-n // 2:]


def _short(v: Any, n: int = 160) -> str:
    s = json.dumps(v, default=str) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + "..."


def _tool_log(calls: list[dict[str, Any]]) -> str:
    if not calls:
        return "  (none)"
    lines = []
    for c in calls[-20:]:
        args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
        res = f"ERROR {c['error']}" if "error" in c else _short(c.get("result"))
        lines.append(f"  - {c['tool']}({args}) -> {res}")
    if len(calls) > 20:
        lines.insert(0, f"  ({len(calls) - 20} earlier calls not shown)")
    return "\n".join(lines)


def _text_only(msg: dict[str, Any]) -> dict[str, Any]:
    """Earlier user messages keep their text only: images are sent for the latest turn."""
    c = msg["content"]
    if isinstance(c, str):
        return msg
    return {"role": msg["role"], "content": "\n".join(p["text"] for p in c if p.get("type") == "text")}
