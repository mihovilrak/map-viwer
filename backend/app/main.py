"""FastAPI application factory.

Run locally with::

    uv run uvicorn app.main:app --reload
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator

import fastapi
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import ConnectionPool

from app import __version__
from app.api import attributes, geometries, ingest, layers, tiles, toolbox
from app.core import config
from app.db.database import create_pool
from app.services.ingestion_job import IngestionJobService
from app.services.toolbox.runner import ToolRunner
from app.services.upload_storage import UploadStorage

logger = logging.getLogger(__name__)

HOUSEKEEPING_INTERVAL_SECONDS = 3600


async def _housekeeping(jobs: IngestionJobService, retention_hours: float) -> None:
    """Purge expired job files now and then every hour until cancelled."""
    while True:
        try:
            purged = await asyncio.to_thread(jobs.purge_finished_jobs, retention_hours)
            if purged:
                logger.info("Purged %d expired ingestion job file(s)", purged)
        except Exception:
            logger.exception("Job housekeeping failed")
        await asyncio.sleep(HOUSEKEEPING_INTERVAL_SECONDS)


async def _tool_housekeeping(runner: ToolRunner, pool: ConnectionPool) -> None:
    """Clean up after tools now and then every hour until cancelled."""
    while True:
        try:
            await asyncio.to_thread(runner.housekeeping, pool)
        except Exception:
            logger.exception("Tool housekeeping failed")
        await asyncio.sleep(HOUSEKEEPING_INTERVAL_SECONDS)


@contextlib.asynccontextmanager
async def lifespan(app: fastapi.FastAPI) -> AsyncGenerator[None]:
    """Prepare storage and the DB pool; recover and clean up after crashes.

    Jobs left active by a previous process are failed and their uploads
    removed. Finished jobs older than ``job_retention_hours`` are purged at
    startup and then hourly. The same goes for runs of tools; the ones that are
    still active at shutdown are stopped.
    """
    settings = config.get_settings()
    settings.ensure_directories()
    jobs = IngestionJobService(settings)
    stale = jobs.fail_stale_jobs()
    if stale:
        logger.warning("Marked %d interrupted ingestion job(s) as failed", stale)
    orphans = UploadStorage(settings).remove_all()
    if orphans:
        logger.warning("Removed %d orphaned upload(s)", orphans)
    runner = ToolRunner(settings)
    stale = runner.store.fail_stale()
    if stale:
        logger.warning("Marked %d interrupted tool run(s) as failed", stale)
    pool = create_pool(settings)
    pool.open(wait=False)
    app.state.pool = pool
    app.state.tool_runner = runner
    housekeeping = [
        asyncio.create_task(_housekeeping(jobs, settings.job_retention_hours)),
        asyncio.create_task(_tool_housekeeping(runner, pool)),
    ]
    try:
        yield
    finally:
        for task in housekeeping:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await asyncio.to_thread(runner.shutdown)
        app.state.tool_runner = None
        app.state.pool = None
        pool.close()


def create_app() -> fastapi.FastAPI:
    """Build the application with routers, CORS and a health check."""
    settings = config.get_settings()
    app = fastapi.FastAPI(title="Map Viewer", version=__version__, lifespan=lifespan)

    app.include_router(ingest.router)
    app.include_router(layers.router)
    app.include_router(attributes.router)
    app.include_router(geometries.router)
    app.include_router(geometries.tools_router)
    app.include_router(toolbox.router)
    app.include_router(toolbox.pipelines_router)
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
