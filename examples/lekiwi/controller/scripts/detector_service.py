#!/usr/bin/env python
"""Detector service for detect_obs(): a YOLO model behind HTTP, on the GPU host (lab server / Jetson Thor).

    python scripts/detector_service.py --weights best.pt [--port 8765] [--imgsz 640] [--device 0]

Listens on 127.0.0.1 only: reach it from the controller through an SSH tunnel, e.g.
    ssh -N -L 8765:127.0.0.1:8765 <gpu-host>
and set `cap.detector.url: http://127.0.0.1:8765` + `cap.detector.source: service` in configs/local.yaml.

API (no state, no auth: keep it on localhost):
    GET  /health          -> {"ok": true, "model": str, "classes": [str]}
    POST /detect?conf=0.3 (body: one JPEG) -> {"model", "ms", "width", "height",
                           "dets": [{"label", "conf", "box": [u0, v0, u1, v1] normalised 0..1}]}

Needs fastapi, uvicorn, ultralytics, torch, pillow on the GPU host (not in the controller's environment).
"""

from __future__ import annotations

import argparse
import io
import time
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request

Predict = Callable[[Any, float], list[dict[str, Any]]]   # (PIL image, conf) -> dets


def create_app(predict: Predict, model_name: str, classes: list[str]) -> FastAPI:
    from PIL import Image  # noqa: PLC0415

    app = FastAPI(title="lekiwi detector")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "model": model_name, "classes": classes}

    @app.post("/detect")
    async def detect(request: Request, conf: float = Query(0.3, ge=0.0, le=1.0)) -> dict[str, Any]:
        body = await request.body()
        if not body or len(body) > 8_000_000:
            raise HTTPException(400, "send one JPEG (at most 8 MB) as the request body")
        try:
            img = Image.open(io.BytesIO(body)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"not an image: {exc}") from exc
        t = time.perf_counter()
        dets = predict(img, conf)
        return {"model": model_name, "ms": round(1000 * (time.perf_counter() - t), 1),
                "width": img.width, "height": img.height, "dets": dets}

    return app


def yolo_predictor(weights: str, imgsz: int, device: str) -> tuple[Predict, list[str]]:
    from ultralytics import YOLO  # noqa: PLC0415

    model = YOLO(weights)
    names = [model.names[i] for i in sorted(model.names)]

    def predict(img: Any, conf: float) -> list[dict[str, Any]]:
        r = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        w, h = img.width, img.height
        return [{"label": names[int(c)], "conf": round(float(s), 3),
                 "box": [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]}
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True)]

    from PIL import Image  # noqa: PLC0415

    predict(Image.new("RGB", (640, 480)), 0.5)   # warm-up (CUDA init, first-call compile)
    return predict, names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    import uvicorn  # noqa: PLC0415

    predict, names = yolo_predictor(a.weights, a.imgsz, a.device)
    uvicorn.run(create_app(predict, a.name or a.weights, names), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
