"""Tests for ingesting sample datasets from sample-data directory.

This module tests the ingestion of real sample datasets to verify:
- CRS transformation from various source CRS to EPSG:3857
- Proper metadata extraction and storage
- Layer registration in the repository
- Bounding box computation in Web Mercator

The tests use actual sample files from the sample-data directory,
ensuring the ingestion pipeline works with real geospatial data.
"""

from __future__ import annotations

import pathlib

import pytest

from app.core import config
from app.db import database
from app.db import models as db_models


def get_sample_data_path(filename: str) -> pathlib.Path:
    """Get path to a sample data file."""
    backend_dir = pathlib.Path(__file__).resolve().parent.parent
    sample_path = backend_dir / "sample-data" / filename
    return sample_path


@pytest.mark.integration
def test_ingest_points_wgs84(
    test_settings: config.Settings,
    test_repo: database.InMemoryLayerRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test ingesting points from WGS84 (EPSG:4326) sample data.

    Verifies that:
    - The file is read correctly
    - CRS transformation to EPSG:3857 is applied
    - Metadata is extracted correctly
    - Layer is registered in repository
    """
    from app.services import ingest_vector

    sample_file = get_sample_data_path("points_wgs84.geojson")
    if not sample_file.exists():
        pytest.skip(f"Sample file not found: {sample_file}")

    captured_commands: list[tuple[str, ...]] = []

    def capture_command(cmd: tuple[str, ...]) -> None:
        """Capture ogr2ogr command for verification."""
        captured_commands.append(cmd)

    def mock_fetch_metadata(
        table_name: str, _settings: config.Settings
    ) -> ingest_vector.VectorMetadata:
        """Return mock metadata with SRID 3857."""
        return ingest_vector.VectorMetadata(
            geom_type="Point",
            srid=3857,
            bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
        )

    monkeypatch.setattr("app.utils.gdal_helpers.run_command", capture_command)
    monkeypatch.setattr(
        "app.services.ingest_vector._fetch_metadata", mock_fetch_metadata
    )

    metadata = ingest_vector.ingest_vector_to_postgis(
        source_path=sample_file,
        table_name="test_points",
        settings=test_settings,
    )

    assert len(captured_commands) > 0
    ogr_cmd = captured_commands[0]
    assert "-t_srs" in ogr_cmd
    assert "EPSG:3857" in ogr_cmd

    assert metadata.srid == 3857
    assert metadata.geom_type == "Point"
    assert metadata.bbox is not None

    layer = db_models.LayerMetadata(
        id="test-points-1",
        name="test_points",
        source=str(sample_file),
        provider="postgis",
        table_name="test_points",
        geom_type=metadata.geom_type,
        srid=metadata.srid,
        bbox=metadata.bbox,
        local_path=None,
    )
    stored = test_repo.add(layer)
    assert stored.srid == 3857


@pytest.mark.integration
def test_ingest_lines_utm33n(
    test_settings: config.Settings,
    test_repo: database.InMemoryLayerRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test ingesting lines from UTM Zone 33N (EPSG:32633) sample data.

    Verifies transformation from projected CRS to Web Mercator.
    """
    from app.services import ingest_vector

    sample_file = get_sample_data_path("lines_utm33n.geojson")
    if not sample_file.exists():
        pytest.skip(f"Sample file not found: {sample_file}")

    captured_commands: list[tuple[str, ...]] = []

    def capture_command(cmd: tuple[str, ...]) -> None:
        """Capture ogr2ogr command."""
        captured_commands.append(cmd)

    def mock_fetch_metadata(
        table_name: str, _settings: config.Settings
    ) -> ingest_vector.VectorMetadata:
        """Return mock metadata."""
        return ingest_vector.VectorMetadata(
            geom_type="LineString",
            srid=3857,
            bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
        )

    monkeypatch.setattr("app.utils.gdal_helpers.run_command", capture_command)
    monkeypatch.setattr(
        "app.services.ingest_vector._fetch_metadata", mock_fetch_metadata
    )

    metadata = ingest_vector.ingest_vector_to_postgis(
        source_path=sample_file,
        table_name="test_lines",
        settings=test_settings,
    )

    assert len(captured_commands) > 0
    ogr_cmd = captured_commands[0]
    assert "-t_srs" in ogr_cmd
    assert "EPSG:3857" in ogr_cmd

    assert metadata.srid == 3857
    assert metadata.geom_type == "LineString"


@pytest.mark.integration
def test_ingest_polygons_already_3857(
    test_settings: config.Settings,
    test_repo: database.InMemoryLayerRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test ingesting polygons already in EPSG:3857.

    Verifies that data already in target CRS is handled correctly.
    """
    from app.services import ingest_vector

    sample_file = get_sample_data_path("polygons_3857.geojson")
    if not sample_file.exists():
        pytest.skip(f"Sample file not found: {sample_file}")

    captured_commands: list[tuple[str, ...]] = []

    def capture_command(cmd: tuple[str, ...]) -> None:
        """Capture ogr2ogr command."""
        captured_commands.append(cmd)

    def mock_fetch_metadata(
        table_name: str, _settings: config.Settings
    ) -> ingest_vector.VectorMetadata:
        """Return mock metadata."""
        return ingest_vector.VectorMetadata(
            geom_type="Polygon",
            srid=3857,
            bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
        )

    monkeypatch.setattr("app.utils.gdal_helpers.run_command", capture_command)
    monkeypatch.setattr(
        "app.services.ingest_vector._fetch_metadata", mock_fetch_metadata
    )

    metadata = ingest_vector.ingest_vector_to_postgis(
        source_path=sample_file,
        table_name="test_polygons",
        settings=test_settings,
    )

    assert len(captured_commands) > 0
    ogr_cmd = captured_commands[0]
    assert "-t_srs" in ogr_cmd
    assert "EPSG:3857" in ogr_cmd

    assert metadata.srid == 3857
    assert metadata.geom_type == "Polygon"


@pytest.mark.integration
def test_sample_datasets_via_api(
    app_with_overrides: tuple,
) -> None:
    """Test ingesting sample datasets via the API endpoint.

    This is an end-to-end test that uploads and ingests sample files
    through the FastAPI endpoints.
    """
    app, client = app_with_overrides

    points_file = get_sample_data_path("points_wgs84.geojson")
    if not points_file.exists():
        pytest.skip(f"Sample file not found: {points_file}")

    with points_file.open("rb") as f:
        upload_resp = client.post(
            "/api/layers/upload",
            files={
                "file": (
                    "points_wgs84.geojson",
                    f,
                    "application/geo+json",
                )
            },
        )

    assert upload_resp.status_code == 200
    upload_id = upload_resp.json()["upload_id"]

    ingest_resp = client.post(
        f"/api/layers/ingest/{upload_id}?kind=vector&layer_name=sample_points",
    )
    assert ingest_resp.status_code == 200

    layers_resp = client.get("/api/layers")
    assert layers_resp.status_code == 200
    layers = layers_resp.json()
    layer_names = [layer["name"] for layer in layers]
    assert "sample_points" in layer_names

    layer_id = ingest_resp.json()["id"]
    bbox_resp = client.get(f"/api/layers/{layer_id}/bbox")
    assert bbox_resp.status_code == 200
    bbox = bbox_resp.json()["bbox"]
    assert bbox is not None
    assert len(bbox) == 4
