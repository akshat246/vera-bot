"""Production entrypoint:  uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1

Single worker on purpose: all state is in-process memory (the judge only needs it for the test
window). Concurrency comes from asyncio, not processes.
"""
import logging
import os

from .asgi import build_app

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = build_app()
