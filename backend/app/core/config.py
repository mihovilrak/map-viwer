"""Application settings loaded from environment variables or a ``.env`` file.

Example:
    >>> from app.core.config import get_settings
    >>> settings = get_settings()
    >>> settings.max_upload_size_bytes
    536870912
"""

from __future__ import annotations

import functools
import json
import pathlib
import tempfile
from typing import Annotated

import pydantic
import pydantic_settings

_DEFAULT_DATA_DIR = pathlib.Path(tempfile.gettempdir()) / "map_viewer"


class Settings(pydantic_settings.BaseSettings):
    """Runtime configuration.

    Every field can be overridden by the upper-case environment variable of
    the same name (``DATABASE_URL``, ``STORAGE_DIR`` ...).

    Attributes:
        database_url: libpq-style PostgreSQL/PostGIS connection URL.
        storage_dir: Working directory for uploads and ingestion job state.
        raster_cache_dir: Directory holding ingested Cloud Optimized GeoTIFFs.
        allow_origins: CORS origins. Accepts a JSON list or a comma-separated
            string in the environment.
        max_upload_size_bytes: Maximum accepted upload size, and the most that one
            tool may load from the web.
        max_zip_members: Maximum number of entries in an uploaded zip archive.
        max_zip_uncompressed_bytes: Maximum total uncompressed size of a zip.
        command_timeout_seconds: Timeout for GDAL/OGR subprocesses, and for each
            query of a tool.
        db_pool_min_size: Minimum connections kept in the pool.
        db_pool_max_size: Maximum connections in the pool.
        db_statement_timeout_ms: Server-side statement timeout per query.
        job_retention_hours: How long finished (completed/failed) job files,
            and runs of tools with their exported files, are kept before
            housekeeping deletes them. ``0`` keeps them forever.
        max_table_page_size: Maximum attribute table rows per request.
        max_selected_features: Maximum features in one attribute selection.
        max_edit_features: Maximum features the geometry editor loads or saves
            at once.
        max_concurrent_runs: Tools that run at the same time; others wait.
    """

    model_config = pydantic_settings.SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    database_url: str = "postgresql://gis:gis@localhost:5432/gis"
    storage_dir: pathlib.Path = _DEFAULT_DATA_DIR / "uploads"
    raster_cache_dir: pathlib.Path = _DEFAULT_DATA_DIR / "cog"
    allow_origins: Annotated[list[str], pydantic_settings.NoDecode] = [
        "http://localhost:5173",
    ]
    max_upload_size_bytes: int = pydantic.Field(default=512 * 1024**2, gt=0)
    max_zip_members: int = pydantic.Field(default=1000, gt=0)
    max_zip_uncompressed_bytes: int = pydantic.Field(default=2 * 1024**3, gt=0)
    command_timeout_seconds: float = pydantic.Field(default=1800, gt=0)
    db_pool_min_size: int = pydantic.Field(default=1, ge=0)
    db_pool_max_size: int = pydantic.Field(default=10, gt=0)
    db_statement_timeout_ms: int = pydantic.Field(default=60_000, ge=0)
    job_retention_hours: float = pydantic.Field(default=168, ge=0)
    max_table_page_size: int = pydantic.Field(default=500, gt=0)
    max_selected_features: int = pydantic.Field(default=100_000, gt=0)
    max_edit_features: int = pydantic.Field(default=5000, gt=0)
    max_concurrent_runs: int = pydantic.Field(default=2, gt=0)

    @pydantic.field_validator("allow_origins", mode="before")
    @classmethod
    def _parse_origins(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("["):
                return json.loads(value)
            return [o.strip() for o in value.split(",") if o.strip()]
        return value

    @property
    def jobs_dir(self) -> pathlib.Path:
        """Directory holding ingestion job state files."""
        return self.storage_dir / "jobs"

    @property
    def uploads_dir(self) -> pathlib.Path:
        """Directory holding raw uploaded files."""
        return self.storage_dir / "uploads"

    @property
    def runs_dir(self) -> pathlib.Path:
        """Directory holding the state and result files of tool runs."""
        return self.storage_dir / "runs"

    @property
    def tool_uploads_dir(self) -> pathlib.Path:
        """Directory holding files uploaded as inputs of tools."""
        return self.storage_dir / "tool_uploads"

    def ensure_directories(self) -> None:
        """Create all working directories if they do not exist yet."""
        for path in (
            self.uploads_dir,
            self.jobs_dir,
            self.runs_dir,
            self.tool_uploads_dir,
            self.raster_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@functools.cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached).

    Also used as a FastAPI dependency, so tests can override it via
    ``app.dependency_overrides[get_settings]``.
    """
    return Settings()
