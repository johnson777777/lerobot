"""FastAPI app: REST + WebSocket for the dashboard and scripts, plus the static dashboard (web/)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

from ..backends.base import RobotBackend
from ..backends.real import ClientFactory
from ..core.config import AppConfig, load_config
from ..core.errors import Conflict, ControlError, InvalidInput, NotFound, Unavailable
from ..core.jpeg import JpegEncoder, default_jpeg_encoder
from ..core.runtime import Runtime
from . import replays as replay_store
from ..core.schemas import (
    BaseCommandRequest,
    ControllerSelect,
    EnqueueRequest,
    EnvironmentSelect,
    ExecutionRef,
    InjectRequest,
    MissionStart,
    MoveRequest,
    VerifyRequest,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

FALLBACK_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>LeKiwi control</title></head>
<body><h1>LeKiwi control server</h1><p>Dashboard not installed (src/lekiwi_control/web/ missing).</p>
<p>API: <a href="/api/status">/api/status</a>, <a href="/api/actions">/api/actions</a>,
<a href="/api/queue">/api/queue</a>, <a href="/docs">/docs</a></p></body></html>"""


def _validation_message(exc: RequestValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
        parts.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
    return "; ".join(parts) or "invalid request"


def _serve_web(path: str) -> Response:
    root = WEB_DIR.resolve()
    target = (root / path).resolve()
    if root in target.parents and target.is_file():
        return FileResponse(target)
    raise NotFound(f"not found: /{path}")


MJPEG_BOUNDARY = "frame"


def create_app(
    config: AppConfig | None = None,
    backend: RobotBackend | None = None,
    real_client_factory: ClientFactory | None = None,
    jpeg_encoder: JpegEncoder | None = None,
) -> FastAPI:
    """`real_client_factory` / `jpeg_encoder` are injection points for tests and dev harnesses."""
    cfg = config or load_config()
    rt = Runtime(cfg, backend=backend, real_client_factory=real_client_factory)
    encoder_state: dict[str, Any] = {"encoder": jpeg_encoder, "reason": None, "probed": jpeg_encoder is not None}

    def encoder() -> JpegEncoder:
        if not encoder_state["probed"]:
            encoder_state["encoder"], encoder_state["reason"] = default_jpeg_encoder()
            encoder_state["probed"] = True
        if encoder_state["encoder"] is None:
            raise Unavailable(encoder_state["reason"])
        return encoder_state["encoder"]

    def camera_source(name: str):  # -> backend with is_open / latest_frame / now (real or paraflex)
        return rt.camera_source(name)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await rt.shutdown()

    app = FastAPI(title="LeKiwi control (PoC)", version="0.1.0", lifespan=lifespan)
    app.state.runtime = rt

    @app.exception_handler(ControlError)
    async def _control_error(_: Request, exc: ControlError) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": _validation_message(exc)}, status_code=400)

    # ---------------------------------------------------------------- reads
    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return rt.status()

    @app.get("/api/actions")
    async def actions() -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in rt.registry.actions()]

    @app.get("/api/stations")
    async def stations() -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in rt.registry.stations]

    @app.get("/api/queue")
    async def queue() -> dict[str, Any]:
        return rt.executor.queue_view()

    @app.get("/api/missions")
    async def missions() -> list[dict[str, str]]:
        return rt.missions()

    @app.get("/api/logs")
    async def logs(limit: int = Query(200, ge=1, le=10000)) -> list[dict[str, Any]]:
        return list(rt.bus.logs)[-limit:]

    @app.get("/api/decisions")
    async def decisions() -> list[dict[str, Any]]:
        return list(rt.bus.decisions)

    # ---------------------------------------------------------------- queue
    @app.post("/api/queue")
    async def enqueue(body: EnqueueRequest) -> dict[str, Any]:
        item = rt.enqueue_human(body.action_id, body.parameters, body.implementation)
        return item.model_dump(mode="json")

    @app.post("/api/queue/run")
    async def run() -> dict[str, Any]:
        rt.executor.run()
        return rt.executor.queue_view()

    @app.post("/api/queue/pause")
    async def pause() -> dict[str, Any]:
        rt.executor.pause()
        return rt.executor.queue_view()

    @app.post("/api/queue/resume")
    async def resume() -> dict[str, Any]:
        rt.executor.resume()
        return rt.executor.queue_view()

    @app.post("/api/queue/clear")
    async def clear() -> dict[str, Any]:
        rt.executor.clear()
        return rt.executor.queue_view()

    @app.post("/api/queue/retry")
    async def retry() -> dict[str, Any]:
        rt.executor.retry()
        return rt.executor.queue_view()

    @app.post("/api/queue/skip")
    async def skip() -> dict[str, Any]:
        rt.executor.skip()
        return rt.executor.queue_view()

    @app.post("/api/queue/{item_id}/remove")
    async def remove(item_id: str) -> dict[str, Any]:
        rt.executor.remove(item_id)
        return rt.executor.queue_view()

    @app.post("/api/queue/{item_id}/move")
    async def move(item_id: str, body: MoveRequest) -> dict[str, Any]:
        rt.executor.move(item_id, body.index)
        return rt.executor.queue_view()

    # ------------------------------------------------------------ execution
    @app.post("/api/execution/stop")
    async def stop() -> dict[str, Any]:
        await rt.stop("stop requested by operator")
        return rt.executor.queue_view()

    @app.post("/api/execution/operator_done")
    async def operator_done(body: ExecutionRef) -> dict[str, Any]:
        return rt.executor.operator_done(body.execution_id).model_dump(mode="json")

    @app.post("/api/execution/verify")
    async def verify(body: VerifyRequest) -> dict[str, Any]:
        item = rt.executor.verify(body.execution_id, body.passed, body.notes)
        await asyncio.sleep(0)  # let the executor apply the result before replying
        return item.model_dump(mode="json")

    @app.post("/api/base/command")
    async def base_command(body: BaseCommandRequest) -> dict[str, Any]:
        return await rt.base_command(body.vx, body.vy, body.wz, body.ttl_ms)

    # ----------------------------------------------------------- selection
    @app.post("/api/controller/select")
    async def select_controller(body: ControllerSelect) -> dict[str, Any]:
        rt.select_controller(body.controller)
        return rt.status()

    @app.post("/api/environment/select")
    async def select_environment(body: EnvironmentSelect) -> dict[str, Any]:
        await rt.select_environment(body.environment)
        return rt.status()

    # ----------------------------------------------------- real robot (read-only)
    @app.post("/api/robot/connect")
    async def robot_connect() -> dict[str, Any]:
        return await rt.robot_connect()

    @app.post("/api/robot/arm")
    async def robot_arm() -> dict[str, Any]:
        return rt.robot_arm()

    @app.post("/api/robot/disarm")
    async def robot_disarm() -> dict[str, Any]:
        return await rt.robot_disarm()

    @app.post("/api/robot/disconnect")
    async def robot_disconnect() -> dict[str, Any]:
        return await rt.robot_disconnect()

    @app.post("/api/sim/reset")
    async def sim_reset() -> dict[str, Any]:
        await rt.reset_sim()
        return rt.robot_state()

    @app.get("/api/robot/state")
    async def robot_state() -> dict[str, Any]:
        return rt.robot_state()

    @app.get("/api/camera/{name}.mjpg")
    async def camera_mjpg(
        name: str,
        request: Request,
        fps: float | None = Query(None, gt=0, le=30),
        quality: int | None = Query(None, ge=10, le=95),
        width: int | None = Query(None, ge=64, le=4096),
        limit: int | None = Query(None, ge=1, description="stop after N frames (tests/debug)"),
    ) -> Response:
        source = camera_source(name)
        enc = encoder()
        stream, env = rt.stream_config(), rt.environment
        period = 1.0 / min(fps or stream.max_fps, stream.max_fps)
        q, w = quality or stream.jpeg_quality, width or stream.max_width

        async def parts() -> AsyncIterator[bytes]:
            sent, last_t = 0, None
            while source.is_open and rt.environment == env:
                latest = source.latest_frame(name)
                if latest is not None and latest[1] != last_t:
                    last_t = latest[1]
                    try:
                        jpg = await asyncio.to_thread(enc, latest[0], q, w)
                    except Exception as exc:
                        rt.bus.log("warn", "api", f"camera {name}: JPEG encode failed: {exc!r}")
                        jpg = None
                    if jpg is not None:
                        yield (f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                               f"Content-Length: {len(jpg)}\r\n\r\n").encode() + jpg + b"\r\n"
                        sent += 1
                        if limit is not None and sent >= limit:
                            return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(period)

        return StreamingResponse(parts(), media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/camera/{name}.jpg")
    async def camera_jpg(name: str, quality: int | None = Query(None, ge=10, le=95),
                         width: int | None = Query(None, ge=64, le=4096)) -> Response:
        source = camera_source(name)
        enc = encoder()
        stream = rt.stream_config()
        latest = source.latest_frame(name)
        if latest is None:
            raise Unavailable(f"no frame yet from camera {name!r}")
        frame, t = latest
        jpg = await asyncio.to_thread(enc, frame, quality or stream.jpeg_quality, width or stream.max_width)
        age = max(0.0, source.now() - t)
        return Response(jpg, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Frame-Age-S": f"{age:.3f}"})

    # -------------------------------------------------------------- mission
    @app.post("/api/mission/start")
    async def mission_start(body: MissionStart) -> dict[str, Any]:
        return rt.start_mission(body.mission_id, body.competition)

    @app.post("/api/mission/stop")
    async def mission_stop() -> dict[str, Any]:
        await rt.stop("mission stopped by operator")
        mission = rt._mission_owner.mission
        return {"mission": mission.model_dump(mode="json") if mission else None, "queue": rt.executor.queue_view()}

    @app.get("/api/rollouts")
    async def rollouts(limit: int = Query(200, ge=1, le=5000)) -> list[dict[str, Any]]:
        return rt.rollouts.rows[-limit:]

    # -------------------------------------------------------------- replays (CaP runs, web/replay.html)
    def cap_log_dir() -> Path:
        d = cfg.cap.log_dir
        if d is None:
            raise NotFound("CaP run logs are off (cap.log_dir: null)")
        return d if Path(d).is_absolute() else cfg.root / d

    @app.get("/api/replays")
    async def replays() -> list[dict[str, Any]]:
        return await asyncio.to_thread(replay_store.list_runs, cap_log_dir())

    @app.get("/api/replays/{run_id}")
    async def replay(run_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(replay_store.load_run, cap_log_dir(), run_id)

    @app.get("/api/replays/{run_id}/frames/{camera}/{n}.jpg", include_in_schema=False)
    async def replay_frame(run_id: str, camera: str, n: int) -> Response:
        return FileResponse(replay_store.frame_path(cap_log_dir(), run_id, camera, n), media_type="image/jpeg",
                            headers={"Cache-Control": "max-age=86400, immutable"})

    @app.post("/api/dev/inject")
    async def inject(body: InjectRequest) -> dict[str, str]:
        rt.inject(body.action_id, body.mode)
        return {"action_id": body.action_id, "mode": body.mode}

    # ------------------------------------------------------------ websocket
    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        q = rt.bus.subscribe()

        try:
            async with anyio.create_task_group() as tg:

                async def sender() -> None:
                    try:
                        await websocket.send_json({"type": "snapshot", "data": rt.snapshot()})
                        while True:
                            await websocket.send_json(await q.get())
                    except (WebSocketDisconnect, RuntimeError, OSError):
                        tg.cancel_scope.cancel()

                async def receiver() -> None:
                    while True:
                        msg = await websocket.receive()
                        if msg["type"] == "websocket.disconnect":
                            tg.cancel_scope.cancel()
                            return

                tg.start_soon(sender)
                tg.start_soon(receiver)
        finally:
            rt.bus.unsubscribe(q)

    # ------------------------------------------------------------ dashboard
    @app.get("/", include_in_schema=False)
    async def index() -> Response:
        index_file = WEB_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(FALLBACK_PAGE)

    @app.get("/static/{path:path}", include_in_schema=False)
    async def static(path: str) -> Response:
        return _serve_web(path)

    @app.get("/{path:path}", include_in_schema=False)
    async def web_file(path: str) -> Response:
        if path.startswith(("api/", "ws/")):
            raise NotFound(f"not found: /{path}")
        return _serve_web(path)

    return app
