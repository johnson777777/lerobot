"""Entry point: `python -m lekiwi_control` / `lekiwi-control`."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from .api.app import create_app
from .core.config import load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lekiwi-control", description="LeKiwi control server (PoC)")
    parser.add_argument("--config", default=None, help="config file (default: configs/default.yaml)")
    parser.add_argument("--host", default=None, help="bind address (default from config: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port (default from config: 8000)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    host = args.host or config.server.host
    port = args.port or config.server.port
    if host not in ("127.0.0.1", "localhost", "::1"):
        logging.getLogger("lekiwi_control").warning(
            "binding to %s: robot control must never be exposed publicly (docs/SAFETY.md)", host
        )
    # Graceful-shutdown timeout: open MJPEG streams would otherwise hold shutdown.
    uvicorn.run(create_app(config), host=host, port=port, log_level="info", timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
