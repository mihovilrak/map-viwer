"""Tests for the ingestion orchestration service (no GDAL, no database)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from rasterio.errors import RasterioError

from app.core.config import Settings
from app.db.database import InMemoryLayerRepository
from app.services import ingest_raster, ingest_table, ingest_vector, ingestion
from app.services.ingestion import (
    IngestionContext,
    detect_file_kind,
    run_ingestion_job,
    user_error_message,
    validate_layer_name,
)
from app.services.ingestion_job import IngestionJobService
from app.services.upload_storage import UploadStorage
from app.utils.gdal_helpers import CommandError


@pytest.mark.parametrize(
    ("filename", "kind"),
    [
        ("roads.GeoJSON", "vector"),
        ("a.shp", "vector"),
        ("a.gpkg", "vector"),
        ("bundle.zip", "vector"),
        ("dem.tif", "raster"),
        ("dem.TIFF", "raster"),
        ("x.jp2", "raster"),
        ("people.CSV", "table"),
        ("people.xlsx", "table"),
        ("people.ods", "table"),
        ("people.dbf", "table"),
        ("photo.png", None),
        ("script.py", None),
        ("noext", None),
    ],
)
def test_detect_file_kind(filename: str, kind: str | None) -> None:
    assert detect_file_kind(filename) == kind


@pytest.mark.parametrize("name", ["Roads", "roads_2024", "My layer (v2).final", "_x"])
def test_validate_layer_name_ok(name: str) -> None:
    assert validate_layer_name(f"  {name} ") == name


@pytest.mark.parametrize(
    "name", ["", "   ", "-leading", "a;DROP TABLE", "<script>", "x" * 101, "a/b"]
)
def test_validate_layer_name_rejects(name: str) -> None:
    with pytest.raises(ValueError, match="Layer name"):
        validate_layer_name(name)


def test_user_error_message() -> None:
    cmd_err = CommandError(["ogr2ogr"], 1, "ERROR 1: boom")
    assert user_error_message(cmd_err) == str(cmd_err)
    assert user_error_message(ValueError("bad data")) == "bad data"
    assert user_error_message(RasterioError("/secret/path")) == (
        "Could not read raster dataset"
    )
    assert user_error_message(RuntimeError("/secret")) == (
        "Internal error during ingestion"
    )


@pytest.fixture
def ctx(
    settings: Settings, repo: InMemoryLayerRepository, fake_pool: Any
) -> IngestionContext:
    return IngestionContext(
        settings=settings,
        pool=fake_pool,
        repo=repo,
        jobs=IngestionJobService(settings),
        uploads=UploadStorage(settings),
    )


def _start(ctx: IngestionContext, filename: str, data: bytes = b"data") -> dict:
    upload_id, path = ctx.uploads.save(io.BytesIO(data), filename, 1024 * 1024)
    kind = detect_file_kind(filename)
    assert kind is not None
    job = ctx.jobs.create_job(
        upload_id=upload_id, filename=filename, kind=kind, layer_name="L"
    )
    return {
        "job_id": job["job_id"],
        "upload_id": upload_id,
        "path": path,
        "kind": kind,
        "layer_name": "L",
        "original_filename": filename,
    }


def test_run_vector_job_success(
    ctx: IngestionContext, fake_ingest: list[dict[str, Any]]
) -> None:
    args = _start(ctx, "points.geojson")
    run_ingestion_job(ctx, **args)

    job = ctx.jobs.get_job(args["job_id"])
    assert job is not None
    assert job["status"] == "completed"
    layer = job["layer"]
    assert layer["provider"] == "postgis"
    assert layer["name"] == "L"
    assert "table_name" not in layer
    assert ctx.repo.get(layer["id"]) is not None
    assert fake_ingest[0]["source"] == str(args["path"])
    assert fake_ingest[0]["pool"] is ctx.pool
    assert not args["path"].parent.exists(), "upload directory must be removed"


def test_run_raster_job_success(
    ctx: IngestionContext, fake_ingest: list[dict[str, Any]]
) -> None:
    args = _start(ctx, "dem.tif")
    run_ingestion_job(ctx, **args)
    job = ctx.jobs.get_job(args["job_id"])
    assert job is not None
    assert job["status"] == "completed"
    assert job["layer"]["provider"] == "cog"
    assert "local_path" not in job["layer"]
    assert fake_ingest[0]["kind"] == "raster"


def test_run_table_job_success(
    ctx: IngestionContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[Any] = []
    monkeypatch.setattr(
        ingest_table, "load_table", lambda *args, **_k: loaded.append(args)
    )
    args = _start(ctx, "people.csv")
    run_ingestion_job(ctx, **args)
    job = ctx.jobs.get_job(args["job_id"])
    assert job is not None
    assert job["status"] == "completed", job["error"]
    layer = job["layer"]
    assert layer["provider"] == "table"
    assert layer["geom_type"] is None
    assert layer["bbox"] is None
    assert loaded == [(args["path"], f"vec_{layer['id']}")]


def test_run_vector_job_without_pool_fails(
    ctx: IngestionContext, fake_ingest: list[dict[str, Any]]
) -> None:
    ctx.pool = None
    args = _start(ctx, "points.geojson")
    run_ingestion_job(ctx, **args)
    job = ctx.jobs.get_job(args["job_id"])
    assert job is not None
    assert job["status"] == "failed"
    assert job["error"] == "Internal error during ingestion"
    assert fake_ingest == []


def test_run_zip_job_uses_vsizip(
    ctx: IngestionContext, fake_ingest: list[dict[str, Any]], tmp_path: Path
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("roads.shp", b"x")
        zf.writestr("roads.dbf", b"x")
    args = _start(ctx, "roads.zip", buf.getvalue())
    run_ingestion_job(ctx, **args)
    assert fake_ingest[0]["source"] == f"/vsizip/{args['path']}/roads.shp"


@pytest.mark.parametrize(
    ("error", "message", "level"),
    [
        (ValueError("no geometry"), "no geometry", "WARNING"),
        (CommandError(["ogr2ogr"], 1, "ERROR 1: bad"), None, "WARNING"),
        (RuntimeError("/internal/secret"), "Internal error during ingestion", "ERROR"),
    ],
)
def test_run_job_failure(
    ctx: IngestionContext,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    message: str | None,
    level: str,
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(ingest_vector, "ingest_vector", _boom)
    args = _start(ctx, "points.geojson")
    with caplog.at_level("WARNING", logger=ingestion.logger.name):
        run_ingestion_job(ctx, **args)

    job = ctx.jobs.get_job(args["job_id"])
    assert job is not None
    assert job["status"] == "failed"
    assert job["error"] == (message if message is not None else str(error))
    assert ctx.repo.all() == []
    assert not args["path"].parent.exists()
    assert any(r.levelname == level for r in caplog.records)


def test_run_job_survives_unknown_job(
    ctx: IngestionContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        ingest_raster, "ingest_raster", lambda *_a, **_k: pytest.fail("not called")
    )
    args = _start(ctx, "dem.tif")
    args["job_id"] = "f" * 32  # job document does not exist
    run_ingestion_job(ctx, **args)  # must not raise
    assert not args["path"].parent.exists()
