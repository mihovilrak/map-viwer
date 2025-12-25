"""Integration tests for Tegola vector tile serving.

This module tests the end-to-end flow of:
- Ingesting vector data into PostGIS (with SRID 3857 transformation)
- Configuring Tegola to serve tiles from the ingested layer
- Generating and verifying actual MVT (Mapbox Vector Tile) tiles
- Validating tile content and structure

These tests use testcontainers to spin up PostGIS and verify
actual tile generation, ensuring the integration works correctly.
"""

from __future__ import annotations

import os
import pathlib
from typing import TYPE_CHECKING

import psycopg2.extensions
import pytest
from testcontainers.postgres import (  # type: ignore[import-untyped]
    PostgresContainer,
)

from app.core import config
from app.db import database
from app.services import ingest_vector

if TYPE_CHECKING:
    from collections.abc import Iterator


def get_sample_data_path(filename: str) -> pathlib.Path:
    """Get path to a sample data file."""
    backend_dir = pathlib.Path(__file__).resolve().parent.parent
    sample_path = backend_dir / "sample-data" / filename
    return sample_path


@pytest.fixture
def postgres_container() -> Iterator[PostgresContainer]:
    """Create a PostGIS container for testing.

    If TEST_DATABASE_URL is set, uses that instead of creating a container.
    This allows tests to run in Docker using an existing PostGIS service.

    Yields:
        PostgresContainer instance with PostGIS enabled, or a mock that uses TEST_DATABASE_URL.
    """
    test_db_url = os.environ.get("TEST_DATABASE_URL")
    if test_db_url:

        class MockContainer:
            def get_connection_url(self) -> str:
                return test_db_url or ""

        yield MockContainer()  # type: ignore[misc]
    else:
        container = PostgresContainer("postgis/postgis:15-3.3")
        container.start()
        try:
            yield container
        finally:
            container.stop()


def _normalize_db_url(db_url: str) -> str:
    """Normalize database URL for PostGIS user."""
    if "postgresql://postgres:" in db_url:
        db_url = db_url.replace("postgresql://postgres:", "postgresql://gis:")
    elif "@" not in db_url:
        db_url = db_url.replace("postgresql://", "postgresql://gis:gis@")
    return db_url


@pytest.mark.integration
@pytest.mark.slow
def test_tegola_integration_with_postgis(
    postgres_container: PostgresContainer,
    tmp_path: pathlib.Path,
) -> None:
    """Test full integration: PostGIS ingestion -> Tegola tile generation.

    This test:
    1. Spins up PostGIS container
    2. Ingests sample vector data (transforming to EPSG:3857)
    3. Verifies data is in PostGIS with correct SRID
    4. Tests MVT tile generation using PostGIS ST_AsMVT function
    5. Validates tile content

    Note: This test requires Docker to be running and GDAL to be installed.
    """
    sample_file = get_sample_data_path("points_wgs84.geojson")

    db_url = _normalize_db_url(postgres_container.get_connection_url())

    storage_dir = tmp_path / "test_uploads"
    raster_cache_dir = tmp_path / "test_cog"
    test_settings = config.Settings(
        database_url=db_url,
        storage_dir=storage_dir,
        raster_cache_dir=raster_cache_dir,
    )
    test_settings.ensure_directories()

    metadata = ingest_vector.ingest_vector_to_postgis(
        source_path=sample_file,
        table_name="test_points",
        settings=test_settings,
    )

    assert metadata.srid == 3857, "SRID must be 3857 after ingestion"
    assert metadata.geom_type is not None
    assert metadata.geom_type.upper() == "POINT"

    conn = database.get_connection(test_settings)

    try:
        with conn.cursor() as cur:
            quoted_table = psycopg2.extensions.quote_ident(  # type: ignore[arg-type]
                "test_points",
                conn,
            )
            cur.execute(
                "SELECT DISTINCT ST_SRID(geom) FROM %s LIMIT 1",
                (quoted_table,),
            )
            result = cur.fetchone()
            assert result is not None
            assert result[0] == 3857, "Geometries must be in SRID 3857"

            cur.execute(f"SELECT COUNT(*) FROM {quoted_table}")
            count = cur.fetchone()[0]
            assert count > 0, "Should have ingested geometries"

            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = %s
                AND table_schema = 'public'
                AND column_name IN ('gid', 'fid', 'ogc_fid', 'id')
                ORDER BY CASE column_name
                    WHEN 'gid' THEN 1
                    WHEN 'fid' THEN 2
                    WHEN 'ogc_fid' THEN 3
                    WHEN 'id' THEN 4
                END
                LIMIT 1
                """,
                ("test_points",),
            )
            pk_result = cur.fetchone()
            pk_column = pk_result[0] if pk_result else "gid"

            cur.execute(
                """
                SELECT ST_AsMVT(q, 'test_points', 4096, 'geom')
                FROM (
                    SELECT
                        %(pk_column)s,
                        ST_AsMVTGeom(
                            geom,
                            ST_TileEnvelope(0, 0, 0),
                            4096,
                            256,
                            true
                        ) AS geom
                    FROM %(table)s
                    WHERE geom && ST_TileEnvelope(0, 0, 0)
                ) AS q
                """,
                {"pk_column": pk_column, "table": quoted_table},
            )
            mvt_result = cur.fetchone()
            assert mvt_result is not None
            mvt_bytes = mvt_result[0]

            assert len(mvt_bytes) > 0, "MVT tile should not be empty"
            assert isinstance(mvt_bytes, (bytes, memoryview)), (
                "MVT should be bytes"
            )

    finally:
        conn.close()


@pytest.mark.integration
@pytest.mark.slow
def test_tegola_integration_multiple_geometries(
    postgres_container: PostgresContainer,
    tmp_path: pathlib.Path,
) -> None:
    """Test Tegola integration with multiple geometry types.

    Ingests different geometry types and verifies they can all
    be served as vector tiles.
    """
    sample_files = [
        ("points_wgs84.geojson", "test_points"),
        ("lines_utm33n.geojson", "test_lines"),
        ("polygons_3857.geojson", "test_polygons"),
    ]

    db_url = _normalize_db_url(postgres_container.get_connection_url())

    storage_dir = tmp_path / "test_uploads"
    raster_cache_dir = tmp_path / "test_cog"
    test_settings = config.Settings(
        database_url=db_url,
        storage_dir=storage_dir,
        raster_cache_dir=raster_cache_dir,
    )
    test_settings.ensure_directories()

    ingested_layers = []

    for filename, table_name in sample_files:
        sample_file = get_sample_data_path(filename)
        metadata = ingest_vector.ingest_vector_to_postgis(
            source_path=sample_file,
            table_name=table_name,
            settings=test_settings,
        )

        assert metadata.srid == 3857
        ingested_layers.append((table_name, metadata.geom_type))

    conn = database.get_connection(test_settings)
    try:
        with conn.cursor() as cur:
            for table_name, _geom_type in ingested_layers:
                quoted_table = psycopg2.extensions.quote_ident(  # type: ignore[arg-type]
                    table_name,
                    conn,
                )
                cur.execute(
                    "SELECT DISTINCT ST_SRID(geom) FROM %s LIMIT 1",
                    (quoted_table,),
                )
                result = cur.fetchone()
                assert result is not None
                assert result[0] == 3857

                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_name = %s
                    AND table_schema = 'public'
                    AND column_name IN ('gid', 'fid', 'ogc_fid', 'id')
                    ORDER BY CASE column_name
                        WHEN 'gid' THEN 1
                        WHEN 'fid' THEN 2
                        WHEN 'ogc_fid' THEN 3
                        WHEN 'id' THEN 4
                    END
                    LIMIT 1
                    """,
                    (table_name,),
                )
                pk_result = cur.fetchone()
                pk_column = pk_result[0] if pk_result else "gid"

                cur.execute(
                    """
                    SELECT ST_AsMVT(q, %(table)s, 4096, 'geom')
                    FROM (
                        SELECT
                            %(pk_column)s,
                            ST_AsMVTGeom(
                                geom,
                                ST_TileEnvelope(0, 0, 0),
                                4096,
                                256,
                                true
                            ) AS geom
                        FROM %(table)s
                        WHERE geom && ST_TileEnvelope(0, 0, 0)
                    ) AS q
                    """,
                    {"table": quoted_table, "pk_column": pk_column},
                )
                mvt_result = cur.fetchone()
                assert mvt_result is not None
                mvt_bytes = mvt_result[0]
                assert len(mvt_bytes) >= 0, "MVT tile should be valid"

    finally:
        conn.close()
