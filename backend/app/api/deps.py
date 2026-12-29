"""FastAPI dependencies shared by the routers."""

from __future__ import annotations

import threading
from typing import Annotated

import fastapi
from psycopg_pool import ConnectionPool

from app.core import config
from app.db.database import LayerRepository, PostgresLayerRepository
from app.services.ingestion_job import IngestionJobService
from app.services.toolbox.listing import Toolbox, default_toolbox
from app.services.toolbox.runner import ToolRunner
from app.services.upload_storage import UploadStorage

SettingsDep = Annotated[config.Settings, fastapi.Depends(config.get_settings)]


def get_pool(request: fastapi.Request) -> ConnectionPool:
    """Return the application's connection pool (created in the lifespan)."""
    pool = getattr(request.app.state, "pool", None)
    if pool is None:
        raise fastapi.HTTPException(status_code=503, detail="Database unavailable")
    return pool


PoolDep = Annotated[ConnectionPool, fastapi.Depends(get_pool)]


def get_repo(pool: PoolDep) -> LayerRepository:
    """Return the layer repository."""
    return PostgresLayerRepository(pool)


def get_job_service(settings: SettingsDep) -> IngestionJobService:
    """Return the ingestion job store."""
    return IngestionJobService(settings)


def get_upload_storage(settings: SettingsDep) -> UploadStorage:
    """Return the upload storage."""
    return UploadStorage(settings)


_runner_lock = threading.Lock()


def get_tool_runner(request: fastapi.Request, settings: SettingsDep) -> ToolRunner:
    """Return the application's tool runner; it is created on first use."""
    state = request.app.state
    with _runner_lock:
        if getattr(state, "tool_runner", None) is None:
            state.tool_runner = ToolRunner(settings)
        return state.tool_runner


def get_toolbox() -> Toolbox:
    """Return the tools that can be run."""
    return default_toolbox()


RepoDep = Annotated[LayerRepository, fastapi.Depends(get_repo)]
JobsDep = Annotated[IngestionJobService, fastapi.Depends(get_job_service)]
UploadsDep = Annotated[UploadStorage, fastapi.Depends(get_upload_storage)]
RunnerDep = Annotated[ToolRunner, fastapi.Depends(get_tool_runner)]
ToolboxDep = Annotated[Toolbox, fastapi.Depends(get_toolbox)]
