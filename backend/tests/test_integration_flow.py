"""Integration: full vector flow through the API against a real PostGIS.

upload -> ogr2ogr into ``layer_data`` -> layer persisted -> MVT tile -> delete.
"""

from __future__ import annotations

import morecantile
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from conftest import SAMPLE_DIR, TESTDATA_DIR

pytestmark = pytest.mark.integration

TMS = morecantile.tms.get("WebMercatorQuad")


def _table_exists(pool: ConnectionPool, table: str) -> bool:
    with pool.connection() as conn:
        row = conn.execute("SELECT to_regclass(%s)", (f"layer_data.{table}",))
        return row.fetchone()[0] is not None  # ty: ignore[not-subscriptable]


def _ingest(client: TestClient, path, name: str) -> dict:
    resp = client.post(
        "/api/layers/upload",
        files={"file": (path.name, path.read_bytes())},
        data={"layer_name": name},
    )
    assert resp.status_code == 202, resp.text
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "completed", job["error"]
    return job["layer"]


def test_vector_upload_tile_delete(
    pg_client: TestClient, pg_pool: ConnectionPool
) -> None:
    layer = _ingest(pg_client, SAMPLE_DIR / "points_wgs84.geojson", "Points")
    assert layer["provider"] == "postgis"
    assert layer["geom_type"] == "MultiPoint"
    assert layer["srid"] == 3857
    table = f"vec_{layer['id']}"
    assert _table_exists(pg_pool, table)

    # Persisted in the layers table and visible through the API.
    assert [item["id"] for item in pg_client.get("/api/layers").json()] == [layer["id"]]

    # "Paris" sample point is at (2E, 48N).
    tile = TMS.tile(2.0, 48.0, 8)
    resp = pg_client.get(f"/tiles/vector/{layer['id']}/{tile.z}/{tile.x}/{tile.y}.pbf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/vnd.mapbox-vector-tile"
    assert b"layer" in resp.content  # MVT layer name
    assert b"name" in resp.content  # feature attributes are encoded

    # A tile far away from every point is empty.
    far = TMS.tile(150.0, -60.0, 8)
    empty = pg_client.get(f"/tiles/vector/{layer['id']}/{far.z}/{far.x}/{far.y}.pbf")
    assert empty.status_code == 204

    assert pg_client.delete(f"/api/layers/{layer['id']}").status_code == 204
    assert not _table_exists(pg_pool, table)
    assert pg_client.get("/api/layers").json() == []


def test_zipped_shapefile_upload(pg_client: TestClient) -> None:
    layer = _ingest(pg_client, TESTDATA_DIR / "sample_shapefile.zip", "Shapefile")
    assert layer["geom_type"] == "MultiPoint"
    assert layer["source"] == "sample_shapefile.zip"


def test_geopackage_upload(pg_client: TestClient) -> None:
    layer = _ingest(pg_client, TESTDATA_DIR / "sample.gpkg", "Cities")
    assert layer["bbox"] is not None


def test_invalid_vector_reports_error(
    pg_client: TestClient, pg_pool: ConnectionPool
) -> None:
    resp = pg_client.post(
        "/api/layers/upload", files={"file": ("broken.geojson", b"{not json")}
    )
    assert resp.status_code == 202
    job = pg_client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "failed"
    assert "ogrinfo failed" in job["error"]
    assert pg_client.get("/api/layers").json() == []
