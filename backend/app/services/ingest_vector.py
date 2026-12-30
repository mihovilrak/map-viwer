"""Vector ingestion: any OGR-readable dataset -> PostGIS table.

Each layer gets its own table ``layer_data.vec_<layer_id>``, with a ``fid``
integer primary key and a ``geom`` column with multi-geometries. Coordinates stay
in the coordinate system of the source, so nothing is lost and tools can measure
in it. The map is drawn in EPSG:3857: a second GiST index on the transformed
geometry (:func:`mapviewer.postgis.create_web_index`) lets tiles find features quickly.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from mapviewer.files import layer_argument
from mapviewer.postgis import create_web_index, fill_unknown_heights, ogr_pg_target
from psycopg import Connection, sql
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.models import BBox, LayerMetadata
from app.utils.gdal_helpers import input_options, run_command
from app.utils.geo import clamp_to_world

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
        [
            *("ogrinfo", "-json", "-so", "-nomd", "-nocount"),
            *input_options(source),
            source,
        ],
        timeout=timeout,
    )
    for layer in json.loads(out).get("layers", []):
        if layer.get("geometryFields"):
            return layer_argument(layer["name"])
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
    """Load a vector dataset into PostGIS, in its own coordinate system.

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
        ValueError: If the dataset has no usable geometry or no coordinate
            system.
    """
    table = table_name_for(layer_id)
    geom_type, srid, bbox = load_vector(source, table, settings=settings, pool=pool)
    return LayerMetadata(
        id=layer_id,
        name=layer_name,
        source=original_filename,
        provider="postgis",
        table_name=table,
        geom_type=geom_type,
        srid=srid,
        bbox=bbox,
    )


def load_vector(
    source: str,
    table: str,
    *,
    settings: Settings,
    pool: ConnectionPool,
    stopped: Callable[[], bool] | None = None,
) -> tuple[str, int, BBox]:
    """Load a vector dataset into a new table of :data:`SCHEMA`.

    Args:
        source: Path (or ``/vsizip/...`` path) of the dataset.
        table: Name of the table; it is dropped if something fails.
        settings: Application settings.
        pool: Database connection pool.
        stopped: Whether to give up, see
            :func:`app.utils.gdal_helpers.run_process`.

    Returns:
        ``(geom_type, srid, bbox)``; ``bbox`` is in EPSG:3857.

    Raises:
        CommandError: If ``ogrinfo``/``ogr2ogr`` fail.
        ValueError: If the dataset has no usable geometry or no coordinate
            system.
    """
    timeout = settings.command_timeout_seconds
    src_layer = first_vector_layer(source, timeout=timeout)
    target, env = ogr_pg_target(settings.database_url)
    command = [
        "ogr2ogr",
        "-f",
        "PostgreSQL",
        *input_options(source),
        target,
        source,
        src_layer,
        "-nln",
        f"{SCHEMA}.{table}",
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
        run_command(command, env=env, timeout=timeout, stopped=stopped)
        geom_type, srid, bbox = fetch_table_metadata(pool, table, timeout=timeout)
        if bbox is None:
            raise ValueError("Dataset contains no features with geometry")
    except Exception:
        drop_table(pool, table)  # ogr2ogr may have left a partial table
        raise
    return geom_type, srid, bbox


def fetch_table_metadata(
    pool: ConnectionPool, table: str, *, timeout: float
) -> tuple[str, int, BBox | None]:
    """Read type, coordinate system and extent of a new table, and index it.

    Args:
        pool: Database connection pool.
        table: Table name inside :data:`SCHEMA`.
        timeout: Seconds a statement may take; large layers need longer than
            the timeout of ordinary requests.

    Returns:
        ``(geom_type, srid, bbox)``; ``bbox`` is in EPSG:3857, and ``None``
        for an empty table.

    Raises:
        ValueError: If the dataset has no coordinate system.
    """
    with pool.connection() as conn:
        conn.execute(
            "SELECT set_config('statement_timeout', %s, true)",
            (str(int(timeout * 1000)),),
        )
        row: Any = conn.execute(
            "SELECT type, srid FROM geometry_columns "
            "WHERE f_table_schema = %s AND f_table_name = %s",
            (SCHEMA, table),
        ).fetchone()
        if row is None or not row[1]:
            raise ValueError("Dataset has no coordinate reference system")
        _repair_heights(conn, table, str(row[0]), int(row[1]))
        create_web_index(conn, SCHEMA, table, row[1])
        bbox = table_extent(conn, table)
    type_, srid = str(row[0]), int(row[1])
    return GEOMETRY_TYPES.get(type_.upper(), type_), srid, bbox


def _repair_heights(conn: Connection, table: str, type_: str, srid: int) -> None:
    """Replace unknown (NaN) heights and measures, which some programs write.

    PostGIS makes x and y unknown too when it transforms such points, so they would
    be missing on the map.
    """
    name = sql.Identifier(SCHEMA, table)
    if not fill_unknown_heights(conn, name):
        logger.warning("Heights of %s are partly unknown and are left out", table)
        # geometry_columns only marks measures ("POINTM"), not heights.
        flat = sql.SQL("geometry({}, {})").format(
            sql.Identifier(type_.upper().removesuffix("M")), sql.Literal(srid)
        )
        conn.execute(
            sql.SQL(
                "ALTER TABLE {} ALTER COLUMN geom TYPE {} USING ST_Force2D(geom)"
            ).format(name, flat)
        )


def table_extent(conn: Connection, table: str) -> BBox | None:
    """Return the EPSG:3857 extent of a layer table, ``None`` if it is empty."""
    row: Any = conn.execute(
        sql.SQL(
            "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) "
            "FROM (SELECT ST_Extent(ST_Transform(geom, 3857)) AS e FROM {}) s"
        ).format(sql.Identifier(SCHEMA, table))
    ).fetchone()
    if row is None or None in row:
        return None
    return clamp_to_world((row[0], row[1], row[2], row[3]))


def drop_table(pool: ConnectionPool, table: str) -> None:
    """Drop a layer table if it exists (best effort, errors are logged)."""
    stmt = sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(SCHEMA, table))
    try:
        with pool.connection() as conn:
            conn.execute(stmt)
    except Exception:
        logger.exception("Failed to drop table %s.%s", SCHEMA, table)
