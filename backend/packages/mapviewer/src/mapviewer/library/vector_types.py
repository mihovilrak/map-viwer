"""Vector geometry: parts, geometry types, Z and M values."""

from __future__ import annotations

import struct

import numpy as np
import psycopg
import rasterio
from psycopg import sql
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError
from rasterio.crs import CRS as RasterCRS  # noqa: N811
from rasterio.io import DatasetReader
from rasterio.windows import Window

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._raster import turn_of
from mapviewer.library._shapes import (
    GROUP,
    LAYER,
    PART,
    RESULT,
    added_fields,
    explode,
    measure,
    numeric_field,
    reshape,
    total,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


@tools.tool(
    "multipart_to_singleparts",
    "Multipart to singleparts",
    inputs=[LAYER],
    outputs=[RESULT],
)
def multipart_to_singleparts(context: RunContext, layer: Vector) -> Vector:
    """Make a feature of each part, for example of each island of a country.

    The attributes are copied; the field ``part`` has the number of the part.
    """
    return explode(context, layer, "parts", "{p}", fields={"part": PART})


@tools.tool(
    "collect_to_multipart",
    "Collect to multipart",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[GROUP],
)
def collect_to_multipart(
    context: RunContext, layer: Vector, field: str | None
) -> Vector:
    """Put features together to one with several parts, without changing the parts.

    Only the chosen field is kept. The field ``count`` has the number of features.
    Polygons that touch or overlap are better merged with "Dissolve".
    """
    ws = Workspace.of(context)
    key: sql.Composable = sql.SQL("")
    group: sql.Composable = sql.SQL("")
    names = []
    if field is not None:
        ws.column(layer, field)
        names.append(field)
        column = identifier("a", field)
        key = sql.SQL(", {} AS {}").format(column, identifier(field))
        group = sql.SQL("GROUP BY {0} ORDER BY {0}").format(column)
    return ws.create_vector(
        sql.SQL(
            "SELECT ST_Collect(d.geom ORDER BY a.fid, d.path) AS geom {} {}"
            " FROM {} AS a CROSS JOIN LATERAL ST_Dump(a.geom) AS d {}"
        ).format(
            key,
            added_fields(names, {"count": "count(DISTINCT a.fid)::integer"}, {}),
            ws.relation(layer),
            group,
        ),
        srid=layer.srid,
        name=f"{layer.name} collected",
        context=context,
    )


@tools.tool(
    "extract_geometry_type",
    "Extract geometry type",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "keep",
            "choice",
            "polygons",
            choices=("points", "lines", "polygons"),
            help="Kind of parts to keep",
        )
    ],
)
def extract_geometry_type(context: RunContext, layer: Vector, keep: str) -> Vector:
    """Keep only the points, lines or polygons of a layer with mixed types.

    Features without that type are left out, and so are the other parts of features
    that have several types.
    """
    return reshape(
        context,
        layer,
        keep,
        "ST_CollectionExtract({g}, {number})",
        number={"points": 1, "lines": 2, "polygons": 3}[keep],
    )


@tools.tool(
    "drop_z_and_m_values",
    "Drop Z and M values",
    inputs=[LAYER],
    outputs=[RESULT],
)
def drop_z_and_m_values(context: RunContext, layer: Vector) -> Vector:
    """Remove heights (Z) and measures (M) from all vertices."""
    return reshape(context, layer, "2D", "ST_Force2D({g})")


@tools.tool(
    "add_z_dimension",
    "Add Z dimension",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[Param("z", "number", 0.0, help="Height for vertices that have none")],
)
def add_z_dimension(context: RunContext, layer: Vector, z: float) -> Vector:
    """Give all vertices the same height. Heights that are there already stay."""
    return reshape(context, layer, "3D", "ST_Force3DZ({g}, {z})", z=z)


@tools.tool(
    "set_z_from_field",
    "Set Z from field",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("z_field", "field", help="Field of the layer with the height"),
        Param("missing", "number", 0.0, help="Height for features without a value"),
    ],
)
def set_z_from_field(
    context: RunContext, layer: Vector, z_field: str, missing: float
) -> Vector:
    """Give all vertices of a feature the height in a field.

    This suits points and contour lines. Existing heights are replaced.
    """
    return reshape(
        context,
        layer,
        "3D",
        "ST_Force3DZ(ST_Force2D({g}), coalesce({z}, {missing}))",
        z=numeric_field(Workspace.of(context), layer, "a", z_field),
        missing=missing,
    )


@tools.tool("extract_z_values", "Extract Z values", inputs=[LAYER], outputs=[RESULT])
def extract_z_values(context: RunContext, layer: Vector) -> Vector:
    """Write the heights of each feature to fields.

    New fields: ``z_minimum``, ``z_maximum`` and ``z_mean``, the mean of all vertices.
    """
    ws = Workspace.of(context)
    if not total(ws, layer, layer.srid, "ST_HasZ({g})::integer"):
        raise ToolError("The layer has no Z values")
    return measure(
        context,
        layer,
        "heights",
        {"z_minimum": "z.low", "z_maximum": "z.high", "z_mean": "z.mean"},
        joins="CROSS JOIN LATERAL (SELECT min(ST_Z(v.geom)) AS low,"
        " max(ST_Z(v.geom)) AS high, avg(ST_Z(v.geom)) AS mean"
        " FROM ST_DumpPoints({g}) AS v) AS z",
    )


@tools.tool(
    "geometry_by_expression",
    "Geometry by expression",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "wkt",
            "expression",
            help="Expression whose result is a geometry as text (WKT), such as"
            " 'POINT(' || \"x\" || ' ' || \"y\" || ')'",
        )
    ],
)
def geometry_by_expression(context: RunContext, layer: Vector, wkt: str) -> Vector:
    """Replace each geometry with one that an expression describes as text.

    The coordinates have to be in the coordinate system of the layer. Features whose
    expression is empty are left out.
    """
    ws = Workspace.of(context)
    value = ws.value(layer, wkt, "text")
    attributes, _ = ws.attributes(layer, "t")
    return ws.create_vector(
        sql.SQL(
            "SELECT t.fid, ST_GeomFromText(nullif({}, ''), {}) AS geom {} FROM {} AS t"
        ).format(value.sql, sql.Literal(layer.srid), attributes, ws.relation(layer)),
        value.params,
        srid=layer.srid,
        name=f"{layer.name} by expression",
        context=context,
    )


@tools.tool(
    "drop_geometries",
    "Drop geometries",
    inputs=[LAYER],
    outputs=[Port("result", "table")],
)
def drop_geometries(context: RunContext, layer: Vector) -> Table:
    """Keep only the attributes, as a table."""
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_table(
        sql.SQL("SELECT a.fid {} FROM {} AS a").format(attributes, ws.relation(layer)),
        name=f"{layer.name} table",
    )


@tools.tool(
    "remove_null_geometries",
    "Remove null geometries",
    inputs=[LAYER],
    outputs=[RESULT],
)
def remove_null_geometries(context: RunContext, layer: Vector) -> Vector:
    """Leave out features without a geometry, or with an empty one.

    The log has their number.
    """
    # create_vector() leaves them out
    return reshape(context, layer, "with geometry", "{g}")


# --- heights from a raster


@tools.tool(
    "drape_on_raster",
    "Drape on raster",
    inputs=[
        LAYER,
        Port("raster", "raster", help="Elevation raster; can be in another system"),
    ],
    outputs=[RESULT],
    params=[
        Param("band", "integer", 1, minimum=1, help="Number of the raster band"),
        Param(
            "missing",
            "number",
            0.0,
            help="Height for vertices outside the raster or where it has no data",
        ),
        Param(
            "factor",
            "number",
            1.0,
            minimum=-1e6,
            maximum=1e6,
            help="Raster values are multiplied by it",
        ),
    ],
)
def drape_on_raster(
    context: RunContext,
    layer: Vector,
    raster: Raster,
    band: int,
    missing: float,
    factor: float,
) -> Vector:
    """Give every vertex the height of the raster cell it lies in.

    Heights are only read at the vertices; use "Densify by interval" first for lines
    with long segments. Existing heights are replaced.
    """
    ws = Workspace.of(context)
    heights = ws.new_table()
    target = sql.Identifier(ws.schema, heights)
    with ws.connection() as conn:
        conn.execute(
            sql.SQL("CREATE TABLE {} (id bigint PRIMARY KEY, shape bytea)").format(
                target
            )
        )
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(layer))
        ).fetchone()
    count = row[0] if row else 0
    without = done = 0
    last = -1
    with rasterio.open(raster.path) as dataset:
        if band > dataset.count:
            raise ToolError(f"The raster has only {dataset.count} bands")
        to_raster = transformer_to(dataset, layer.srid)
        while True:
            context.progress(0.9 * done / max(count, 1))
            with ws.connection() as conn:
                rows = conn.execute(
                    sql.SQL(
                        "SELECT a.fid, ST_AsBinary(ST_Force2D(a.geom), 'NDR')"
                        " FROM {} AS a WHERE a.fid > {} AND NOT ST_IsEmpty(a.geom)"
                        " ORDER BY a.fid LIMIT 1000"
                    ).format(ws.relation(layer), sql.Literal(last))
                ).fetchall()
                if not rows:
                    break
                shapes = [bytes(shape) for _, shape in rows]
                found = [find_vertices(shape) for shape in shapes]
                xy = np.concatenate(
                    [
                        np.frombuffer(shape, np.uint8)[at[:, None] + np.arange(16)]
                        for shape, (_, at) in zip(shapes, found, strict=True)
                    ]
                )
                xy = np.frombuffer(xy.tobytes(), "<f8").reshape(-1, 2)
                z = values_at(dataset, band, to_raster, xy) * factor
                empty = np.isnan(z)
                without += int(empty.sum())
                z[empty] = missing
                # COPY needs a cursor that talks to the server directly
                with (
                    psycopg.Cursor(conn) as cursor,
                    cursor.copy(
                        sql.SQL("COPY {} (id, shape) FROM STDIN").format(target)
                    ) as copy,
                ):
                    start = 0
                    for (fid, _), shape, (types, at) in zip(
                        rows, shapes, found, strict=True
                    ):
                        part = z[start : start + len(at)]
                        copy.write_row((fid, with_heights(shape, types, at, part)))
                        start += len(at)
            last = rows[-1][0]
            done += len(rows)
    if without:
        context.log(f"{without} vertices have no raster value", "warning")
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, ST_GeomFromWKB(h.shape, {}) AS geom {} FROM {} AS a"
            " JOIN {} AS h ON h.id = a.fid"
        ).format(sql.Literal(layer.srid), attributes, ws.relation(layer), target),
        srid=layer.srid,
        name=f"{layer.name} 3D",
        context=context,
    )


def transformer_to(dataset: DatasetReader, srid: int) -> Transformer:
    """Return what moves coordinates from a system to that of a raster.

    Raises:
        ToolError: If that is not possible.
    """
    crs: RasterCRS | None = dataset.crs
    if crs is None:
        raise ToolError("The raster has no coordinate system")
    try:
        return Transformer.from_crs(
            CRS.from_epsg(srid), CRS.from_wkt(crs.to_wkt()), always_xy=True
        )
    except CRSError:
        raise ToolError(
            "The layer cannot be moved to the coordinate system of the raster"
        ) from None


def values_at(
    dataset: DatasetReader, band: int, to_raster: Transformer, xy: np.ndarray
) -> np.ndarray:
    """Return the raster values at some vertices; not a number where there are none.

    Args:
        dataset: Open raster.
        band: Number of the band, from 1.
        to_raster: From :func:`transformer_to`.
        xy: Coordinates of the vertices, one row for each.
    """
    x, y = to_raster.transform(xy[:, 0], xy[:, 1])
    x = _within(np.asarray(x), dataset)
    return sample_cells(dataset, band, x, np.asarray(y))


def find_vertices(shape: bytes) -> tuple[list[int], np.ndarray]:
    """Return where the types and vertices are in a two-dimensional WKB geometry.

    Args:
        shape: Geometry in little-endian byte order.

    Returns:
        Position in bytes of each type number, and of the x of each vertex.

    Raises:
        ToolError: If the geometry has curves.
    """
    types: list[int] = []
    vertices: list[np.ndarray] = []

    def points(at: int) -> int:
        (count,) = struct.unpack_from("<I", shape, at)
        vertices.append(at + 4 + 16 * np.arange(count))
        return at + 4 + 16 * count

    def read(at: int) -> int:
        types.append(at + 1)
        (kind,) = struct.unpack_from("<I", shape, at + 1)
        at += 5
        if kind == 1:
            vertices.append(np.array([at]))
            return at + 16
        if kind == 2:
            return points(at)
        if kind not in (3, 4, 5, 6, 7):
            raise ToolError("Curved geometries are not supported")
        (count,) = struct.unpack_from("<I", shape, at)
        at += 4
        for _ in range(count):
            at = points(at) if kind == 3 else read(at)
        return at

    read(0)
    return types, np.concatenate([np.empty(0, np.int64), *vertices])


def with_heights(
    shape: bytes, types: list[int], vertices: np.ndarray, z: np.ndarray
) -> bytes:
    """Return a two-dimensional WKB geometry with a height at each vertex.

    Args:
        shape: Geometry in little-endian byte order.
        types: From :func:`find_vertices`.
        vertices: From :func:`find_vertices`.
        z: The heights, in the same order.
    """
    data = bytearray(shape)
    for at in types:
        (kind,) = struct.unpack_from("<I", data, at)
        struct.pack_into("<I", data, at, kind + 1000)
    return np.insert(
        np.frombuffer(bytes(data), np.uint8),
        np.repeat(vertices + 16, 8),
        np.frombuffer(z.astype("<f8").tobytes(), np.uint8),
    ).tobytes()


def _within(x: np.ndarray, dataset: DatasetReader) -> np.ndarray:
    """Move longitudes by whole turns onto a raster that goes from 0 to 360 degrees."""
    turn = turn_of(dataset.crs)
    if turn is None:
        return x
    west, _, east, _ = dataset.bounds
    with np.errstate(invalid="ignore"):
        return np.where((x < west) | (x > east), west + (x - west) % turn, x)


def sample_cells(
    dataset: DatasetReader, band: int, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Return the values of the cells at some places.

    Args:
        dataset: Open raster.
        band: Number of the band, from 1.
        x: Coordinates in the system of the raster.
        y: Coordinates in the system of the raster.

    Returns:
        The values; not a number outside the raster and where it has no data.
    """
    inverse = ~dataset.transform
    col = inverse.a * x + inverse.b * y + inverse.c
    row = inverse.d * x + inverse.e * y + inverse.f
    width, height = dataset.width, dataset.height
    near = 1e-6  # places on the edge belong to the raster
    inside = np.flatnonzero(
        (col >= -near) & (col <= width + near) & (row >= -near) & (row <= height + near)
    )
    result = np.full(len(x), np.nan)
    if not len(inside):
        return result
    cols = np.clip(np.floor(col[inside]), 0, width - 1).astype(np.int64)
    rows = np.clip(np.floor(row[inside]), 0, height - 1).astype(np.int64)
    # read one square of 512 cells after the other
    square = rows // 512 * (width // 512 + 1) + cols // 512
    order = np.argsort(square, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(square[order])) + 1):
        left, top = int(cols[group].min()), int(rows[group].min())
        right, bottom = int(cols[group].max()), int(rows[group].max())
        data = dataset.read(
            band,
            window=Window(left, top, right - left + 1, bottom - top + 1),
            masked=True,
        )
        values = data[rows[group] - top, cols[group] - left]
        result[inside[group]] = np.ma.filled(values.astype(np.float64), np.nan)
    return result * dataset.scales[band - 1] + dataset.offsets[band - 1]
