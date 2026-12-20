"""FastAPI application factory.

Run locally with::

    uv run uvicorn app.main:app --reload
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncGenerator

import fastapi
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import ingest, layers, tiles
from app.core import config
from app.db.database import create_pool
from app.services.ingestion_job import IngestionJobService

logger = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def lifespan(app: fastapi.FastAPI) -> AsyncGenerator[None]:
    """Create directories and the DB pool; recover interrupted jobs."""
    settings = config.get_settings()
    settings.ensure_directories()
    stale = IngestionJobService(settings).fail_stale_jobs()
    if stale:
        logger.warning("Marked %d interrupted ingestion job(s) as failed", stale)
    pool = create_pool(settings)
    pool.open(wait=False)
    app.state.pool = pool
    try:
        yield
    finally:
        app.state.pool = None
        pool.close()


def create_app() -> fastapi.FastAPI:
    """Build the application with routers, CORS and a health check."""
    settings = config.get_settings()
    app = fastapi.FastAPI(title="Map Viewer", version=__version__, lifespan=lifespan)

    app.include_router(ingest.router)
    app.include_router(layers.router)
    app.include_router(tiles.router)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allow_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    return app


app = create_app()
