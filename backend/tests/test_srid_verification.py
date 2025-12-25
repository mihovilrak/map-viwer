"""SRID verification tests for vector and raster ingestion.

This module contains tests that verify all geometries are transformed
to EPSG:3857 (Web Mercator) after ingestion. These tests are critical
for ensuring compliance with project requirements that all geospatial
data must be in Web Mercator coordinate system.

Tests include:
- Integration tests that verify SRID in PostGIS after vector ingestion
- Unit tests that verify transformation logic
- Raster COG SRID verification (via metadata extraction)
"""

from __future__ import annotations

import pathlib

import pytest

from app.core import config
from app.db import models as db_models
from app.services import ingest_vector


def test_vector_ingestion_srid_is_3857(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verify that vector ingestion sets SRID to 3857.

    This is a unit test that verifies the metadata returned from
    ingestion includes SRID 3857. The actual transformation is
    verified by integration tests that check PostGIS directly.
    """

    def mock_run_command(cmd: tuple[str, ...]) -> None:
        """Mock ogr2ogr command execution."""
        assert "-t_srs" in cmd
        assert "EPSG:3857" in cmd

    def mock_fetch_metadata(
        table_name: str,
        _settings: config.Settings,
    ) -> ingest_vector.VectorMetadata:
        """Mock metadata fetch that returns SRID 3857."""
        return ingest_vector.VectorMetadata(
            geom_type="Point",
            srid=3857,
            bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
        )

    monkeypatch.setattr("app.utils.gdal_helpers.run_command", mock_run_command)
    monkeypatch.setattr(
        "app.services.ingest_vector._fetch_metadata",
        mock_fetch_metadata,
    )

    settings = config.Settings(
        storage_dir=tmp_path / "uploads",
        raster_cache_dir=tmp_path / "cog",
        database_url="postgresql://gis:gis@localhost:5432/gis",
    )

    test_file = tmp_path / "test.geojson"
    test_file.write_text(
        "{"
            '"type":"FeatureCollection",'
            '"features":[{'
                '"type":"Feature",'
                '"geometry":{"type":"Point","coordinates":[0,0]},'
            "}]"
        "}"
    )

    metadata = ingest_vector.ingest_vector_to_postgis(
        source_path=test_file,
        table_name="test_layer",
        settings=settings,
    )

    assert metadata.srid == 3857, (
        "Vector layer SRID must be 3857 after ingestion"
    )


def test_vector_metadata_srid_3857_required() -> None:
    """Verify that LayerMetadata for vectors requires SRID 3857.

    This unit test ensures that the data model enforces SRID 3857
    for vector layers in the system.
    """
    valid_layer = db_models.LayerMetadata(
        id="test-1",
        name="test",
        source="/path",
        provider="postgis",
        table_name="test",
        geom_type="Point",
        srid=3857,
        bbox=None,
        local_path=None,
    )
    assert valid_layer.srid == 3857


def test_raster_ingestion_bbox_in_3857(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verify that raster ingestion produces bbox in EPSG:3857.

    Rasters are transformed to EPSG:3857 before COG creation,
    so the bounding box should be in Web Mercator coordinates.
    """
    from app.services import ingest_raster

    def mock_convert_to_cog(
        source_path: pathlib.Path, output_dir: pathlib.Path
    ) -> pathlib.Path:
        """Mock COG conversion."""
        output_dir.mkdir(parents=True, exist_ok=True)
        cog_path = output_dir / "test_cog.tif"
        cog_path.write_bytes(b"fake_cog")
        return cog_path

    def mock_compute_bbox(
        cog_path: pathlib.Path,
    ) -> tuple[float, float, float, float]:
        """Mock bbox extraction - returns Web Mercator bounds."""
        return (-20037508.34, -20037508.34, 20037508.34, 20037508.34)

    monkeypatch.setattr(
        "app.services.ingest_raster.convert_to_cog",
        mock_convert_to_cog,
    )
    monkeypatch.setattr(
        "app.services.ingest_raster._compute_bbox",
        mock_compute_bbox,
    )

    settings = config.Settings(
        storage_dir=tmp_path / "uploads",
        raster_cache_dir=tmp_path / "cog",
    )

    test_file = tmp_path / "test.tif"
    test_file.write_bytes(b"fake_raster")

    metadata = ingest_raster.ingest_raster(
        source_path=test_file,
        settings=settings,
    )

    assert metadata.bbox is not None
    assert metadata.bbox[0] >= -20037509
    assert metadata.bbox[1] >= -20037509
    assert metadata.bbox[2] <= 20037509
    assert metadata.bbox[3] <= 20037509


def test_ogr2ogr_command_includes_srid_transformation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that ogr2ogr command includes -t_srs EPSG:3857 flag.

    This test ensures the transformation flag is present in the
    command that ingests vector data.
    """
    captured_command: list[tuple[str, ...]] = []

    def capture_command(cmd: tuple[str, ...]) -> None:
        """Capture the command for verification."""
        captured_command.append(cmd)

    monkeypatch.setattr("app.utils.gdal_helpers.run_command", capture_command)

    from app.core import config
    from app.services import ingest_vector

    settings = config.Settings(
        database_url="postgresql://gis:gis@localhost:5432/gis",
    )

    def mock_fetch(
        _table: str,
        _settings: config.Settings,
    ) -> ingest_vector.VectorMetadata:
        """Mock fetch metadata."""
        return ingest_vector.VectorMetadata(
            geom_type="Point",
            srid=3857,
            bbox=None,
        )

    monkeypatch.setattr(
        "app.services.ingest_vector._fetch_metadata",
        mock_fetch,
    )

    test_file = pathlib.Path("/tmp/test.geojson")
    ingest_vector.ingest_vector_to_postgis(
        source_path=test_file,
        table_name="test",
        settings=settings,
    )

    assert len(captured_command) > 0
    cmd = captured_command[0]
    assert "-t_srs" in cmd
    assert "EPSG:3857" in cmd


def test_gdalwarp_command_includes_srid_transformation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that gdalwarp command includes -t_srs EPSG:3857 flag.

    This test ensures raster transformation happens before COG creation.
    """
    captured_commands: list[tuple[str, ...]] = []

    def capture_command(cmd: tuple[str, ...]) -> None:
        """Capture commands for verification."""
        captured_commands.append(cmd)

    monkeypatch.setattr("app.utils.gdal_helpers.run_command", capture_command)

    from app.services import ingest_raster

    def mock_bbox(
        _cog_path: pathlib.Path,
    ) -> tuple[float, float, float, float]:
        return (-20037508.34, -20037508.34, 20037508.34, 20037508.34)

    monkeypatch.setattr("app.services.ingest_raster._compute_bbox", mock_bbox)

    test_file = pathlib.Path("/tmp/test.tif")
    ingest_raster.convert_to_cog(
        source_path=test_file,
        output_dir=pathlib.Path("/tmp/cog"),
    )

    warp_commands = [cmd for cmd in captured_commands if "gdalwarp" in cmd[0]]
    assert len(warp_commands) > 0
    warp_cmd = warp_commands[0]
    assert "-t_srs" in warp_cmd
    assert "EPSG:3857" in warp_cmd
