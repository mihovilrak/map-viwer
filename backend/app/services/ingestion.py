"""Ingestion orchestration: file-type detection, zip handling, job execution."""

from __future__ import annotations

import dataclasses
import logging
import re
import uuid
from pathlib import Path, PurePosixPath
from typing import Literal

from psycopg_pool import ConnectionPool
from rasterio.errors import RasterioError

from app.core.config import Settings
from app.db.database import LayerRepository
from app.schemas import LayerOut
from app.services import ingest_raster, ingest_table, ingest_vector
from app.services.ingestion_job import IngestionJobService
from app.services.upload_storage import UploadStorage
from app.utils.files import check_zip
from app.utils.gdal_helpers import CommandError

logger = logging.getLogger(__name__)

FileKind = Literal["vector", "raster", "table"]

VECTOR_EXTENSIONS = frozenset(
    {".geojson", ".json", ".shp", ".gpkg", ".kml", ".kmz", ".gml", ".gpx"}
    | {".dxf", ".fgb", ".zip"}
)
RASTER_EXTENSIONS = frozenset({".tif", ".tiff", ".geotiff", ".img", ".jp2"})
TABLE_EXTENSIONS = frozenset({".csv", ".xlsx", ".ods", ".dbf"})

# Preferred "main" dataset inside a zip archive, in priority order.
_ZIP_PRIORITY = (".shp", ".gpkg", ".fgb", ".geojson", ".json", ".kml", ".gml")
_ZIP_PRIORITY += (".gpx", ".dxf")

LAYER_NAME_PATTERN = re.compile(r"^[\w][\w .\-()]{0,99}$")


def detect_file_kind(filename: str) -> FileKind | None:
    """Classify a filename as vector, raster or table by extension.

    Example:
        >>> detect_file_kind("roads.GeoJSON")
        'vector'
        >>> detect_file_kind("dem.tif")
        'raster'
        >>> detect_file_kind("people.csv")
        'table'
    """
    suffix = Path(filename).suffix.lower()
    if suffix in VECTOR_EXTENSIONS:
        return "vector"
    if suffix in RASTER_EXTENSIONS:
        return "raster"
    if suffix in TABLE_EXTENSIONS:
        return "table"
    return None


def validate_layer_name(name: str) -> str:
    """Validate and normalize a user-supplied layer display name.

    Allowed: letters, digits, underscore, space, dot, dash and parentheses,
    1-100 characters, starting with a letter/digit/underscore.

    Raises:
        ValueError: If the name is not allowed.
    """
    name = name.strip()
    if not LAYER_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            "Layer name must be 1-100 characters: letters, digits, spaces, "
            "'_', '-', '.', '(' or ')'"
        )
    return name


def resolve_zip_source(zip_path: Path, settings: Settings) -> str:
    """Pick the dataset inside a zip archive and return a ``/vsizip/`` path.

    Nothing is extracted to disk; GDAL reads the archive directly (including
    shapefile sidecar files). The archive is checked against member-count and
    uncompressed-size limits to defuse zip bombs.

    Args:
        zip_path: Uploaded archive.
        settings: Application settings with the zip limits.

    Returns:
        GDAL virtual path of the main dataset.

    Raises:
        ValueError: If the archive is invalid, too large, or has no dataset.
    """
    infos = check_zip(zip_path, settings)

    def _visible(name: str) -> bool:
        parts = PurePosixPath(name).parts
        return not any(p.startswith(".") or p == "__MACOSX" for p in parts)

    names = sorted((i.filename for i in infos if _visible(i.filename)), key=len)
    for ext in _ZIP_PRIORITY:
        for name in names:
            if name.lower().endswith(ext):
                return f"/vsizip/{zip_path}/{name}"
    raise ValueError("No supported vector dataset found in zip archive")


def user_error_message(exc: BaseException) -> str:
    """Turn an ingestion exception into a message safe to show users."""
    if isinstance(exc, CommandError):
        return str(exc)
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, RasterioError):
        return "Could not read raster dataset"
    return "Internal error during ingestion"


@dataclasses.dataclass(slots=True)
class IngestionContext:
    """Everything a background ingestion job needs."""

    settings: Settings
    pool: ConnectionPool | None
    repo: LayerRepository
    jobs: IngestionJobService
    uploads: UploadStorage


def run_ingestion_job(
    ctx: IngestionContext,
    *,
    job_id: str,
    upload_id: str,
    path: Path,
    kind: FileKind,
    layer_name: str,
    original_filename: str,
) -> None:
    """Execute an ingestion job (blocking; runs in a worker thread).

    Updates the job document as it progresses and always removes the upload
    directory at the end. Never raises: failures are recorded on the job.

    Args:
        ctx: Shared services.
        job_id: Job to update.
        upload_id: Upload directory to process and clean up.
        path: Saved upload file.
        kind: ``"vector"``, ``"raster"`` or ``"table"``.
        layer_name: Validated display name.
        original_filename: Filename as uploaded, recorded as layer source.
    """
    layer_id = uuid.uuid4().hex
    try:
        ctx.jobs.mark_processing(job_id)
        if kind != "raster" and ctx.pool is None:
            raise RuntimeError("database pool is not available")
        if kind == "table" and ctx.pool is not None:
            layer = ingest_table.ingest_table(
                path,
                layer_id=layer_id,
                layer_name=layer_name,
                original_filename=original_filename,
                settings=ctx.settings,
                pool=ctx.pool,
            )
        elif kind == "vector" and ctx.pool is not None:
            source = (
                resolve_zip_source(path, ctx.settings)
                if path.suffix.lower() == ".zip"
                else str(path)
            )
            layer = ingest_vector.ingest_vector(
                source,
                layer_id=layer_id,
                layer_name=layer_name,
                original_filename=original_filename,
                settings=ctx.settings,
                pool=ctx.pool,
            )
        else:
            layer = ingest_raster.ingest_raster(
                str(path),
                layer_id=layer_id,
                layer_name=layer_name,
                original_filename=original_filename,
                settings=ctx.settings,
            )
        ctx.repo.add(layer)
        ctx.jobs.complete(job_id, LayerOut.from_metadata(layer).model_dump(mode="json"))
        logger.info("Job %s completed: layer %s (%s)", job_id, layer.id, kind)
    except Exception as exc:
        level = (
            logging.WARNING
            if isinstance(exc, (ValueError, CommandError))
            else logging.ERROR
        )
        logger.log(level, "Job %s failed", job_id, exc_info=True)
        try:
            ctx.jobs.fail(job_id, user_error_message(exc))
        except Exception:
            logger.exception("Could not record failure of job %s", job_id)
    finally:
        ctx.uploads.delete(upload_id)
