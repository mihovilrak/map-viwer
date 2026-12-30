"""Integration: schema, repository, MVT rendering and coordinate systems."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.database import PostgresLayerRepository
from app.db.models import LayerMetadata
from app.services import vector_tiles
from app.services.ingest_vector import (
    drop_table,
    fetch_table_metadata,
    ingest_vector,
)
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
        srid = layer.srid
        world = vector_tiles.render_mvt(pg_pool, layer.table_name, 0, 0, 0, srid)
        assert world
        assert b"Zagreb" in world
        assert b"population" in world  # attributes are encoded
        # z=2 tile (3, 3) is the south-east Pacific: no points.
        assert vector_tiles.render_mvt(pg_pool, layer.table_name, 2, 3, 3, srid) == b""
    finally:
        drop_table(pg_pool, layer.table_name)


def test_dataset_without_coordinate_system_is_rejected(
    pg_settings: Settings, pg_pool: ConnectionPool, tmp_path: Path
) -> None:
    source = tmp_path / "local.csv"
    source.write_text("name,WKT\na,POINT (1 2)\n", encoding="utf-8")
    layer_id = uuid.uuid4().hex
    with pytest.raises(ValueError, match="no coordinate reference system"):
        ingest_vector(
            str(source),
            layer_id=layer_id,
            layer_name="local",
            original_filename="local.csv",
            settings=pg_settings,
            pool=pg_pool,
        )
    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT to_regclass(%s)", (f"layer_data.vec_{layer_id}",)
        ).fetchone()
    assert row == (None,)


def test_new_layer_in_a_national_grid(pg_client: TestClient) -> None:
    """Editing uses EPSG:3857 while the data is stored in EPSG:3765."""
    created = pg_client.post(
        "/api/layers",
        json={"name": "Parcels", "geometry_type": "Polygon", "srid": 3765},
    )
    assert created.status_code == 201, created.text
    base = f"/api/layers/{created.json()['id']}"
    assert created.json()["srid"] == 3765

    x, y = 1778000.0, 5748000.0  # Zagreb
    ring = [[x, y], [x + 100, y], [x + 100, y + 100], [x, y + 100], [x, y]]
    saved = pg_client.post(
        f"{base}/features/save",
        json={
            "added": [
                {"id": -1, "geometry": {"type": "Polygon", "coordinates": [ring]}}
            ]
        },
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["layer"]["bbox"] == pytest.approx(
        [x, y, x + 100, y + 100], abs=1e-3
    )

    page = pg_client.post(
        f"{base}/features/query", json={"bbox": [x + 1, y + 1, x + 2, y + 2]}
    ).json()
    [feature] = page["features"]
    [[got]] = feature["geometry"]["coordinates"]
    for point, expected in zip(sorted(got[:-1]), sorted(ring[:-1]), strict=True):
        assert point == pytest.approx(expected, abs=1e-3)

    extent = pg_client.post(
        f"{base}/selection/bbox", json={"fids": [feature["fid"]]}
    ).json()
    assert extent["bbox"] == pytest.approx([x, y, x + 100, y + 100], abs=1e-3)
    assert pg_client.get(
        f"/tiles/vector/{created.json()['id']}/0/0/0.pbf"
    ).status_code in (200, 204)


def test_new_layer_in_an_unknown_coordinate_system(pg_client: TestClient) -> None:
    resp = pg_client.post(
        "/api/layers", json={"name": "X", "geometry_type": "Point", "srid": 999_998}
    )
    assert resp.status_code == 400
    assert "999998" in resp.json()["detail"]


@pytest.mark.parametrize(
    ("type_", "shapes", "expected"),
    [
        # The height comes from the other point of the line.
        (
            "LineStringZ",
            ["LINESTRING Z (15 45 NaN, 16 46 7)"],
            ["LINESTRING Z (15 45 7,16 46 7)"],
        ),
        # Nothing is known about the second point, so the layer has no heights.
        (
            "PointZ",
            ["POINT Z (15 45 3)", "POINT Z (16 46 NaN)", None],
            ["POINT(15 45)", "POINT(16 46)", None],
        ),
        ("PointM", ["POINT M (15 45 NaN)"], ["POINT(15 45)"]),
        ("GeometryZ", ["POINT Z (15 45 NaN)"], ["POINT(15 45)"]),
        ("PointZM", ["POINT ZM (15 45 1 2)"], ["POINT ZM (15 45 1 2)"]),
    ],
)
def test_features_with_unknown_heights_stay_on_the_map(
    pg_pool: ConnectionPool,
    type_: str,
    shapes: list[str | None],
    expected: list[str | None],
) -> None:
    table = f"vec_{uuid.uuid4().hex}"
    name = sql.Identifier("layer_data", table)
    with pg_pool.connection() as conn:
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} (fid serial PRIMARY KEY, geom geometry({}, 4326))"
            ).format(name, sql.Identifier(type_))
        )
        for shape in shapes:
            conn.execute(
                sql.SQL(
                    "INSERT INTO {} (geom) VALUES (ST_GeomFromText(%s, 4326))"
                ).format(name),
                (shape,),
            )
    try:
        _type, srid, bbox = fetch_table_metadata(pg_pool, table, timeout=30)
        with pg_pool.connection() as conn:
            rows = conn.execute(
                sql.SQL(
                    "SELECT ST_AsText(geom), ST_X(ST_Transform(ST_Centroid(geom), 3857))"
                    " FROM {} ORDER BY fid"
                ).format(name)
            ).fetchall()
    finally:
        drop_table(pg_pool, table)
    assert srid == 4326
    assert bbox is not None
    assert not any(math.isnan(edge) for edge in bbox)
    assert [shape for shape, _x in rows] == expected
    assert not any(x is not None and math.isnan(x) for _shape, x in rows)


def test_drop_table_is_idempotent(pg_pool: ConnectionPool) -> None:
    drop_table(pg_pool, "vec_does_not_exist")
