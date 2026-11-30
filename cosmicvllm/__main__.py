from __future__ import annotations

import argparse
import os
import uvicorn

from .api import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="cosmicvllm", description="CosmicVLLM Local Multi-Engine Runtime Server")
    sub = parser.add_subparsers(dest="cmd")
    serve = sub.add_parser("serve", help="Run the CosmicVLLM API & UI gateway")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=1234)
    args = parser.parse_args()

    host = getattr(args, "host", "0.0.0.0")
    port = getattr(args, "port", 1234)
    app = create_app()
    access_log = os.environ.get("COSMICVLLM_ACCESS_LOG", "0").strip().lower() in ("1", "true", "yes")
    uvicorn.run(app, host=host, port=port, log_level="info", access_log=access_log)


if __name__ == "__main__":
    main()
