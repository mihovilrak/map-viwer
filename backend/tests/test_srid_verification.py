"""Integration: database schema, Postgres repository and MVT rendering."""

from __future__ import annotations

import uuid

import pytest
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.database import PostgresLayerRepository
from app.db.models import LayerMetadata
from app.services import vector_tiles
from app.services.ingest_vector import drop_table, ingest_vector
from conftest import SAMPLE_DIR

pytestmark = pytest.mark.integration


def test_migrations_applied(pg_pool: ConnectionPool) -> None:
    with pg_pool.connection() as conn:
        schema = conn.execute(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = 'layer_data'"
        ).fetchone()
        index = conn.execute(
            "SELECT 1 FROM pg_indexes WHERE indexname = 'ix_layers_created_at'"
        ).fetchone()
        postgis = conn.execute("SELECT postgis_version()").fetchone()
    assert schema is not None
    assert index is not None
    assert postgis is not None


def test_postgres_repository_roundtrip(pg_repo: PostgresLayerRepository) -> None:
    first = LayerMetadata(
        id=uuid.uuid4().hex,
        name="Raster",
        source="dem.tif",
        provider="cog",
        geom_type="raster",
        srid=3857,
        bbox=(1.0, 2.0, 3.0, 4.0),
        local_path="/data/cog/x.tif",
    )
    second = LayerMetadata(
        id=uuid.uuid4().hex,
        name="No bbox",
        source="x.geojson",
        provider="postgis",
        table_name="vec_x",
    )
    pg_repo.add(first)
    pg_repo.add(second)

    got = pg_repo.get(first.id)
    assert got is not None
    assert got.bbox == (1.0, 2.0, 3.0, 4.0)
    assert got.local_path == "/data/cog/x.tif"
    assert got.created_at.tzinfo is not None
    second_got = pg_repo.get(second.id)
    assert second_got is not None
    assert second_got.bbox is None
    assert {layer.id for layer in pg_repo.all()} == {first.id, second.id}

    # add() is an upsert
    first.name = "Renamed"
    pg_repo.add(first)
    renamed = pg_repo.get(first.id)
    assert renamed is not None
    assert renamed.name == "Renamed"

    assert pg_repo.delete(first.id) is True
    assert pg_repo.delete(first.id) is False
    assert pg_repo.get(first.id) is None
    assert pg_repo.get("missing") is None


def test_render_mvt_attributes_and_buffer(
    pg_settings: Settings, pg_pool: ConnectionPool
) -> None:
    layer = ingest_vector(
        str(SAMPLE_DIR / "points_wgs84.geojson"),
        layer_id=uuid.uuid4().hex,
        layer_name="pts",
        original_filename="points_wgs84.geojson",
        settings=pg_settings,
        pool=pg_pool,
    )
    assert layer.table_name is not None
    try:
        world = vector_tiles.render_mvt(pg_pool, layer.table_name, 0, 0, 0)
        assert world
        assert b"Zagreb" in world
        assert b"population" in world  # attributes are encoded
        # z=2 tile (3, 3) is the south-east Pacific: no points.
        assert vector_tiles.render_mvt(pg_pool, layer.table_name, 2, 3, 3) == b""
    finally:
        drop_table(pg_pool, layer.table_name)


def test_drop_table_is_idempotent(pg_pool: ConnectionPool) -> None:
    drop_table(pg_pool, "vec_does_not_exist")
