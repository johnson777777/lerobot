"""JPEG encoding for camera endpoints, without new hard dependencies.

Frames from LeKiwiClient are numpy uint8 arrays, RGB order, (H, W, 3)
(docs/REAL_BACKEND.md). Uses OpenCV if importable, else Pillow, else none.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# encoder(frame, quality, max_width) -> JPEG bytes
JpegEncoder = Callable[[Any, int, "int | None"], bytes]


def _cv2_encoder() -> JpegEncoder:
    import cv2  # noqa: PLC0415

    def encode(frame: Any, quality: int, max_width: int | None) -> bytes:
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            frame = cv2.resize(frame, (max_width, max(1, round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # OpenCV encodes BGR
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise ValueError("cv2.imencode failed")
        return buf.tobytes()

    return encode


def _pil_encoder() -> JpegEncoder:
    import io  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    def encode(frame: Any, quality: int, max_width: int | None) -> bytes:
        img = Image.fromarray(frame)  # RGB
        if max_width and img.width > max_width:
            img = img.resize((max_width, max(1, round(img.height * max_width / img.width))))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=int(quality))
        return out.getvalue()

    return encode


def default_jpeg_encoder() -> tuple[JpegEncoder | None, str | None]:
    """(encoder, None) or (None, reason)."""
    errors = []
    for name, make in (("opencv", _cv2_encoder), ("Pillow", _pil_encoder)):
        try:
            return make(), None
        except ImportError as exc:
            errors.append(f"{name}: {exc}")
    return None, "no JPEG encoder: install opencv-python-headless or Pillow (" + "; ".join(errors) + ")"
