"""Upload endpoint and ingestion job status.

Uploads are saved to disk, then ingested in a background task: vectors go to
PostGIS via ``ogr2ogr``, rasters become Cloud Optimized GeoTIFFs via
``gdal_translate``. Both keep their coordinate system. Files without geometry become
plain tables. Clients poll the job endpoint until the job is ``completed`` or
``failed``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import fastapi
from fastapi.concurrency import run_in_threadpool

from app.api import deps
from app.schemas import JobOut, UploadAccepted
from app.services import ingestion
from app.services.upload_storage import UploadTooLargeError, sanitize_filename

router = fastapi.APIRouter(prefix="/api/layers", tags=["ingest"])


def _default_layer_name(filename: str) -> str:
    stem = Path(filename).stem.lstrip("-._")[:100]
    return stem or "layer"


@router.post(
    "/upload",
    status_code=fastapi.status.HTTP_202_ACCEPTED,
    responses={400: {}, 413: {}, 422: {}},
)
async def upload_layer(
    file: Annotated[fastapi.UploadFile, fastapi.File()],
    background: fastapi.BackgroundTasks,
    settings: deps.SettingsDep,
    pool: deps.PoolDep,
    repo: deps.RepoDep,
    jobs: deps.JobsDep,
    uploads: deps.UploadsDep,
    layer_name: Annotated[str | None, fastapi.Form()] = None,
) -> UploadAccepted:
    """Upload a vector, raster or table file and start ingesting it.

    Supported vector formats: GeoJSON, Shapefile (as .zip), GeoPackage, KML/KMZ,
    GML, GPX, DXF, FlatGeobuf, or a .zip containing one of these. Supported
    raster formats: GeoTIFF, Erdas Imagine (.img), JPEG2000. Supported table
    formats: CSV, Excel (.xlsx), OpenDocument (.ods), dBase (.dbf); the first row
    must hold the column names.

    Args:
        file: The uploaded file.
        background: Background task runner.
        settings: Application settings.
        pool: Database pool.
        repo: Layer repository.
        jobs: Job store.
        uploads: Upload storage.
        layer_name: Optional display name; defaults to the filename stem.

    Returns:
        The job id to poll at ``GET /api/layers/jobs/{job_id}``.
    """
    filename = sanitize_filename(file.filename)
    kind = ingestion.detect_file_kind(filename)
    if kind is None:
        raise fastapi.HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {Path(filename).suffix or filename}",
        )
    try:
        name = ingestion.validate_layer_name(
            layer_name
            if layer_name and layer_name.strip()
            else _default_layer_name(filename)
        )
    except ValueError as exc:
        raise fastapi.HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        upload_id, path = await run_in_threadpool(
            uploads.save, file.file, filename, settings.max_upload_size_bytes
        )
    except UploadTooLargeError as exc:
        raise fastapi.HTTPException(status_code=413, detail=str(exc)) from exc
    finally:
        await file.close()

    job = jobs.create_job(
        upload_id=upload_id, filename=filename, kind=kind, layer_name=name
    )
    ctx = ingestion.IngestionContext(
        settings=settings, pool=pool, repo=repo, jobs=jobs, uploads=uploads
    )
    background.add_task(
        ingestion.run_ingestion_job,
        ctx,
        job_id=job["job_id"],
        upload_id=upload_id,
        path=path,
        kind=kind,
        layer_name=name,
        original_filename=filename,
    )
    return UploadAccepted(
        job_id=job["job_id"],
        upload_id=upload_id,
        filename=filename,
        status=job["status"],
    )


@router.get("/jobs/{job_id}", responses={404: {}})
def get_job_status(job_id: str, jobs: deps.JobsDep) -> JobOut:
    """Return the state of an ingestion job.

    Args:
        job_id: Job id returned by the upload endpoint.
        jobs: Job store.

    Returns:
        The job, including the created layer once ``status`` is ``completed``.
    """
    job = jobs.get_job(job_id)
    if job is None:
        raise fastapi.HTTPException(status_code=404, detail="Job not found")
    return JobOut.model_validate(job)
