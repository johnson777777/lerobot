"""Client of scripts/detector_service.py (stdlib HTTP): JPEG in, normalised boxes out."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class DetectorError(Exception):
    pass


class DetectorClient:
    def __init__(self, url: str, timeout_s: float = 5.0) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def _get(self, req: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 - configured local URL
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            raise DetectorError(f"detector HTTP {exc.code}: {exc.read()[:200]!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DetectorError(f"detector unreachable at {self.url} (SSH tunnel up?): {exc}") from exc

    def health(self) -> dict[str, Any]:
        return self._get(urllib.request.Request(f"{self.url}/health"))

    def detect(self, jpeg: bytes, conf: float) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.url}/detect?conf={conf:.3f}", data=jpeg, method="POST",
                                     headers={"Content-Type": "image/jpeg"})
        out = self._get(req)
        if not isinstance(out.get("dets"), list):
            raise DetectorError(f"bad detector reply: {str(out)[:200]}")
        return out
