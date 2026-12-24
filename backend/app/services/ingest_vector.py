"""Vector ingestion: any OGR-readable dataset -> PostGIS table in EPSG:3857.

Each layer gets its own table ``layer_data.vec_<layer_id>``, with a ``fid``
integer primary key and a ``geom`` column (multi-geometries, EPSG:3857) with a
GiST index, ready for ``ST_AsMVT`` tile rendering.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from psycopg import Connection, sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.models import BBox, LayerMetadata
from app.utils.gdal_helpers import run_command

logger = logging.getLogger(__name__)

SCHEMA = "layer_data"

GEOMETRY_TYPES = {
    "POINT": "Point",
    "MULTIPOINT": "MultiPoint",
    "LINESTRING": "LineString",
    "MULTILINESTRING": "MultiLineString",
    "POLYGON": "Polygon",
    "MULTIPOLYGON": "MultiPolygon",
    "GEOMETRYCOLLECTION": "GeometryCollection",
}


def table_name_for(layer_id: str) -> str:
    """Return the PostGIS table name used for a layer id."""
    return f"vec_{layer_id}"


def ogr_pg_target(database_url: str) -> tuple[str, dict[str, str]]:
    """Build an OGR ``PG:`` datasource string without the password.

    The password is returned separately as ``PGPASSWORD`` so it is passed via
    the environment rather than being visible in the process list.

    Args:
        database_url: libpq URL or key/value connection string.

    Returns:
        ``(pg_datasource, extra_env)``.
    """
    params = conninfo_to_dict(database_url)
    password = params.pop("password", None)
    env = {"PGPASSWORD": str(password)} if password else {}
    return f"PG:{make_conninfo('', **params)}", env


def first_vector_layer(source: str, *, timeout: float | None = None) -> str:
    """Return the name of the first layer with geometry in a dataset.

    Args:
        source: Path (or GDAL virtual path) of the dataset.
        timeout: Subprocess timeout in seconds.

    Raises:
        ValueError: If the dataset has no layer with geometry.
        CommandError: If ``ogrinfo`` cannot open the dataset.
    """
    out = run_command(
        ["ogrinfo", "-json", "-so", "-nomd", "-nocount", source], timeout=timeout
    )
    for layer in json.loads(out).get("layers", []):
        if layer.get("geometryFields"):
            return layer["name"]
    raise ValueError("Dataset contains no layer with geometry")


def ingest_vector(
    source: str,
    *,
    layer_id: str,
    layer_name: str,
    original_filename: str,
    settings: Settings,
    pool: ConnectionPool,
) -> LayerMetadata:
    """Load a vector dataset into PostGIS, reprojected to EPSG:3857.

    Args:
        source: Path (or ``/vsizip/...`` path) of the dataset.
        layer_id: Id of the layer to create; determines the table name.
        layer_name: Display name.
        original_filename: Uploaded filename, recorded as the layer source.
        settings: Application settings.
        pool: Database connection pool.

    Returns:
        Metadata for the new layer (not yet persisted in the repository).

    Raises:
        CommandError: If ``ogrinfo``/``ogr2ogr`` fail.
        ValueError: If the dataset has no usable geometry.
    """
    timeout = settings.command_timeout_seconds
    src_layer = first_vector_layer(source, timeout=timeout)
    table = table_name_for(layer_id)
    target, env = ogr_pg_target(settings.database_url)
    command = [
        "ogr2ogr",
        "-f",
        "PostgreSQL",
        target,
        source,
        src_layer,
        "-nln",
        f"{SCHEMA}.{table}",
        "-t_srs",
        "EPSG:3857",
        "-nlt",
        "PROMOTE_TO_MULTI",
        "-lco",
        "GEOMETRY_NAME=geom",
        "-lco",
        "FID=fid",
        "-lco",
        "SPATIAL_INDEX=GIST",
    ]
    try:
        run_command(command, env=env, timeout=timeout)
        geom_type, bbox = fetch_table_metadata(pool, table)
    except Exception:
        drop_table(pool, table)  # ogr2ogr may have left a partial table
        raise
    if bbox is None:
        drop_table(pool, table)
        raise ValueError("Dataset contains no features with geometry")
    return LayerMetadata(
        id=layer_id,
        name=layer_name,
        source=original_filename,
        provider="postgis",
        table_name=table,
        geom_type=geom_type,
        srid=3857,
        bbox=bbox,
    )


def fetch_table_metadata(
    pool: ConnectionPool, table: str
) -> tuple[str | None, BBox | None]:
    """Read geometry type and EPSG:3857 extent of an ingested table.

    Args:
        pool: Database connection pool.
        table: Table name inside :data:`SCHEMA`.

    Returns:
        ``(geom_type, bbox)``; ``bbox`` is ``None`` for an empty table.
    """
    with pool.connection() as conn:
        row: Any = conn.execute(
            "SELECT type FROM geometry_columns "
            "WHERE f_table_schema = %s AND f_table_name = %s",
            (SCHEMA, table),
        ).fetchone()
        bbox = table_extent(conn, table)
    raw_type = row[0] if row else None
    geom_type = GEOMETRY_TYPES.get(str(raw_type).upper(), raw_type)
    return geom_type, bbox


def table_extent(conn: Connection, table: str) -> BBox | None:
    """Return the EPSG:3857 extent of a layer table, ``None`` if it is empty."""
    row: Any = conn.execute(
        sql.SQL(
            "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) "
            "FROM (SELECT ST_Extent(geom) AS e FROM {}) s"
        ).format(sql.Identifier(SCHEMA, table))
    ).fetchone()
    if row is None or None in row:
        return None
    return float(row[0]), float(row[1]), float(row[2]), float(row[3])


def drop_table(pool: ConnectionPool, table: str) -> None:
    """Drop a layer table if it exists (best effort, errors are logged)."""
    stmt = sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(SCHEMA, table))
    try:
        with pool.connection() as conn:
            conn.execute(stmt)
    except Exception:
        logger.exception("Failed to drop table %s.%s", SCHEMA, table)
