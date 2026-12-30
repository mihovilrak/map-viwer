"""Mapbox Vector Tile rendering straight from PostGIS (``ST_AsMVT``)."""

from __future__ import annotations

from mapviewer.postgis import web_geometry
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.services.ingest_vector import SCHEMA

MVT_LAYER_NAME = "layer"
"""Name of the single layer inside every tile (the client-side ``source-layer``)."""

EXTENT = 4096
BUFFER = 256
"""Margin around a tile, 32 of its 512 pixels. Symbols that reach further from their
point are cut off at the edges of tiles."""

_TILE_SQL = """
WITH bounds AS (SELECT ST_TileEnvelope(%(z)s, %(x)s, %(y)s) AS env)
SELECT ST_AsMVT(mvt, %(layer)s, {extent}, 'geom', 'fid')
FROM (
    SELECT
        t.fid,
        ST_AsMVTGeom({geometry}, bounds.env, {extent}, {buffer}, true) AS geom,
        to_jsonb(t) - 'geom' - 'fid' AS props
    FROM {table} AS t, bounds
    WHERE {geometry} && ST_Expand(bounds.env, {margin})
) AS mvt
WHERE mvt.geom IS NOT NULL
"""


def render_mvt(
    pool: ConnectionPool, table: str, z: int, x: int, y: int, srid: int | None
) -> bytes:
    """Render one XYZ tile of a ``layer_data`` table as MVT.

    Feature attributes are taken from all non-geometry columns. ``fid`` is used
    as the feature id.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.
        z: Zoom level.
        x: Tile column.
        y: Tile row.
        srid: Coordinate system of the layer; ``None`` if it is not known.

    Returns:
        Encoded tile; empty bytes if no features intersect the tile.
    """
    # Buffer the envelope by the MVT buffer so features just outside still
    # contribute clipped geometry (avoids seams at tile edges).
    tile_size_m = 2 * 20037508.342789244 / (1 << z)
    query = sql.SQL(_TILE_SQL).format(
        table=sql.Identifier(SCHEMA, table),
        geometry=web_geometry(srid),
        extent=sql.Literal(EXTENT),
        buffer=sql.Literal(BUFFER),
        margin=sql.Literal(tile_size_m * BUFFER / EXTENT),
    )
    with pool.connection() as conn:
        row = conn.execute(
            query, {"z": z, "x": x, "y": y, "layer": MVT_LAYER_NAME}
        ).fetchone()
    return bytes(row[0]) if row and row[0] else b""
