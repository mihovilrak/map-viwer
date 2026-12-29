"""Integration: sample datasets keep the coordinate system of their source."""

from __future__ import annotations

import uuid

import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.database import PostgresLayerRepository
from app.services.ingest_vector import SCHEMA, ingest_vector
from app.utils.geo import bbox_to_lonlat
from conftest import SAMPLE_DIR

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("filename", "geom_type", "count", "srid", "lonlat"),
    [
        # Croatian cities, Pula to Osijek and Dubrovnik to Varaždin.
        ("points_wgs84.geojson", "MultiPoint", 13, 4326, (13.85, 42.65, 18.7, 46.31)),
        # Motorways in UTM 33N.
        (
            "lines_utm33n.geojson",
            "MultiLineString",
            5,
            32633,
            (14.46, 43.07, 19.08, 46.39),
        ),
        # National parks, already Web Mercator.
        (
            "polygons_3857.geojson",
            "MultiPolygon",
            8,
            3857,
            (13.72, 42.73, 17.63, 45.47),
        ),
    ],
)
def test_sample_dataset(
    pg_settings: Settings,
    pg_pool: ConnectionPool,
    pg_repo: PostgresLayerRepository,
    filename: str,
    geom_type: str,
    count: int,
    srid: int,
    lonlat: tuple[float, float, float, float],
) -> None:
    layer_id = uuid.uuid4().hex
    layer = ingest_vector(
        str(SAMPLE_DIR / filename),
        layer_id=layer_id,
        layer_name=filename,
        original_filename=filename,
        settings=pg_settings,
        pool=pg_pool,
    )
    pg_repo.add(layer)  # registered so the fixture drops the table afterwards

    assert layer.geom_type == geom_type
    assert layer.srid == srid
    assert layer.bbox is not None
    got = bbox_to_lonlat(layer.bbox)
    assert got == pytest.approx(lonlat, abs=0.15)

    assert layer.table_name is not None
    table = sql.Identifier(SCHEMA, layer.table_name)
    with pg_pool.connection() as conn:
        srids = conn.execute(
            sql.SQL("SELECT DISTINCT ST_SRID(geom) FROM {}").format(table)
        ).fetchall()
        n = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(table)).fetchone()
        columns = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s",
                (SCHEMA, layer.table_name),
            ).fetchall()
        }
        indexes = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s",
            (SCHEMA, layer.table_name),
        ).fetchall()
    assert srids == [(srid,)]
    assert n is not None
    assert n[0] == count
    assert {"fid", "geom", "name"} <= columns
    gist = [r[0].lower() for r in indexes if "gist" in r[0].lower()]
    assert len(gist) == (1 if srid == 3857 else 2)
    assert any("st_transform" in definition for definition in gist) is (srid != 3857)
