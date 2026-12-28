"""Single-worker Uvicorn launcher tuned for low-memory environments."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.getenv("RIA_HOST", "127.0.0.1")
    port = int(os.getenv("RIA_PORT", "8000"))
    log_level = os.getenv("RIA_LOG_LEVEL", "info")

    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        workers=1,
        reload=False,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
