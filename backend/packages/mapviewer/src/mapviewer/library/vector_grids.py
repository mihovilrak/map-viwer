"""Vector creation and sampling: grids over a layer or an extent."""

from __future__ import annotations

import dataclasses
import math
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    RESULT,
    check_amount,
    in_system,
    number,
    srid_of,
    transformed,
)
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

AREA = Port(
    "layer", "vector", optional=True, help="The result covers the extent of this layer"
)
EXTENT = Param(
    "extent",
    "extent",
    None,
    help="West, south, east and north in EPSG:3857, the system of the map; used instead"
    " of the extent of the layer",
)
CRS = Param(
    "crs",
    "crs",
    None,
    help="Coordinate system of the result. Empty: that of the layer, or the UTM zone if"
    " there is only an extent",
)
TOUCHING = Param(
    "only_at_features",
    "boolean",
    False,
    help="Leave out what does not touch a feature of the layer",
)
ROUND = Param(
    "round_start",
    "boolean",
    False,
    help="Start at a multiple of the size instead of the south-west corner, so that"
    " grids of different layers fit together",
)
Extent = tuple[float, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class Area:
    """A rectangle in a system in metres.

    Attributes:
        srid: Coordinate system of the result.
        metric: Coordinate system of the rectangle.
        west: Smallest x.
        south: Smallest y.
        east: Largest x.
        north: Largest y.
    """

    srid: int
    metric: int
    west: float
    south: float
    east: float
    north: float

    @property
    def box(self) -> sql.Composed:
        """The rectangle for a query."""
        return _envelope(
            [number(v) for v in (self.west, self.south, self.east, self.north)],
            self.metric,
        )


def _envelope(sides: list[sql.Composed], srid: int) -> sql.Composed:
    return sql.SQL("ST_MakeEnvelope({}, {})").format(
        sql.SQL(", ").join(sides), sql.Literal(srid)
    )


def _bounds(ws: Workspace, layer: Vector, srid: int) -> tuple[float, ...]:
    """Return the extent of a layer in some coordinate system."""
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e)"
                " FROM (SELECT ST_Extent({}) AS e FROM {} AS a) AS s"
            ).format(
                transformed(sql.Identifier("a", "geom"), layer.srid, srid),
                ws.relation(layer),
            )
        ).fetchone()
    if row is None or row[0] is None:
        raise ToolError(f"{layer.name or 'The input'} has no features")
    return tuple(row)


def _source(
    ws: Workspace, layer: Vector | None, extent: Extent | None, srid: int
) -> Vector:
    """Return a layer that covers the area the user chose."""
    if extent is None:
        if layer is None:
            raise ToolError("Choose a layer or an extent")
        return layer
    size = max(extent[2] - extent[0], extent[3] - extent[1])
    if extent[0] == extent[2] or extent[1] == extent[3]:
        raise ToolError("The extent has no area")
    box = sql.SQL("ST_Segmentize({}, {})").format(
        _envelope([number(v) for v in extent], WEB_SRID), number(size / 50)
    )
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom").format(transformed(box, WEB_SRID, srid)),
        srid=srid,
        name="The extent",
    )


def area_of(
    context: RunContext,
    layer: Vector | None,
    extent: Extent | None,
    crs: int | str | None,
) -> Area:
    """Return the rectangle to fill."""
    ws = Workspace.of(context)
    srid = layer.srid if layer is not None else None
    if crs is not None:
        srid = srid_of(ws, crs)
    source = in_system(ws, _source(ws, layer, extent, srid or 4326), srid or 4326)
    metric = ws.metric_srid(source)
    if metric != srid:
        context.log(f"Measuring in EPSG:{metric}")
    return Area(srid or metric, metric, *_bounds(ws, source, metric))


def result_name(layer: Vector | None, text: str) -> str:
    return f"{layer.name} {text}" if layer is not None else text.capitalize()


def _touching(
    context: RunContext,
    layer: Vector | None,
    metric: int,
    shape: sql.Composable,
    wanted: bool,
) -> sql.Composable:
    """Return the condition that a shape touches a feature, if that is wanted."""
    if not wanted:
        return sql.SQL("true")
    if layer is None:
        raise ToolError("Choose a layer to keep only what touches its features")
    ws = Workspace.of(context)
    return sql.SQL(
        "EXISTS (SELECT 1 FROM {} AS b WHERE ST_Intersects(b.geom, {}))"
    ).format(ws.relation(in_system(ws, layer, metric)), shape)


def _steps(length: float, size: float) -> int:
    """Return how many cells are needed to cover a length."""
    return max(1, math.ceil(length / size - 1e-9))


# --- grids


def _cells(
    context: RunContext,
    layer: Vector | None,
    area: Area,
    width: float,
    height: float,
    round_start: bool,
    only_at_features: bool,
) -> Vector:
    west, south = area.west, area.south
    if round_start:
        west = math.floor(west / width) * width
        south = math.floor(south / height) * height
    columns = _steps(area.east - west, width)
    rows = _steps(area.north - south, height)
    check_amount(columns * rows, "cells")
    ws = Workspace.of(context)

    def side(start: float, size: float, position: LiteralString) -> sql.Composed:
        return sql.SQL("{} + {} * {}").format(
            number(start), sql.SQL(position), number(size)
        )

    cell = _envelope(
        [
            side(west, width, "c.n"),
            side(south, height, "r.n"),
            side(west, width, "(c.n + 1)"),
            side(south, height, "(r.n + 1)"),
        ],
        area.metric,
    )
    return ws.create_vector(
        sql.SQL(
            'SELECT {} AS geom, c.n + 1 AS "column", r.n + 1 AS "row"'
            " FROM generate_series(0, {}) AS r(n)"
            " CROSS JOIN generate_series(0, {}) AS c(n) WHERE {} ORDER BY r.n, c.n"
        ).format(
            transformed(cell, area.metric, area.srid),
            sql.Literal(rows - 1),
            sql.Literal(columns - 1),
            _touching(context, layer, area.metric, cell, only_at_features),
        ),
        srid=area.srid,
        name=result_name(layer, "grid"),
    )


@tools.tool(
    "square_grid",
    "Square grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("size", "number", minimum=0.001, help="Side of a cell, in metres"),
        EXTENT,
        CRS,
        ROUND,
        TOUCHING,
    ],
)
def square_grid(
    context: RunContext,
    layer: Vector | None,
    size: float,
    extent: Extent | None,
    crs: int | str | None,
    round_start: bool,
    only_at_features: bool,
) -> Vector:
    """Create square cells over a layer or an extent.

    The fields ``column`` and ``row`` are counted from 1 in the south-west corner. The
    sides follow a coordinate system in metres. At most 1,000,000 cells are possible.
    """
    area = area_of(context, layer, extent, crs)
    return _cells(context, layer, area, size, size, round_start, only_at_features)


@tools.tool(
    "rectangular_grid",
    "Rectangular grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("width", "number", minimum=0.001, help="Of a cell, in metres"),
        Param("height", "number", minimum=0.001, help="Of a cell, in metres"),
        EXTENT,
        CRS,
        ROUND,
        TOUCHING,
    ],
)
def rectangular_grid(
    context: RunContext,
    layer: Vector | None,
    width: float,
    height: float,
    extent: Extent | None,
    crs: int | str | None,
    round_start: bool,
    only_at_features: bool,
) -> Vector:
    """Create rectangular cells over a layer or an extent.

    The fields ``column`` and ``row`` are counted from 1 in the south-west corner. The
    sides follow a coordinate system in metres. At most 1,000,000 cells are possible.
    """
    area = area_of(context, layer, extent, crs)
    return _cells(context, layer, area, width, height, round_start, only_at_features)


@tools.tool(
    "hexagon_grid",
    "Hexagon grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param(
            "side",
            "number",
            minimum=0.001,
            help="Side of a cell, in metres; a cell is twice as wide",
        ),
        EXTENT,
        CRS,
        TOUCHING,
    ],
)
def hexagon_grid(
    context: RunContext,
    layer: Vector | None,
    side: float,
    extent: Extent | None,
    crs: int | str | None,
    only_at_features: bool,
) -> Vector:
    """Create hexagon cells over a layer or an extent.

    Grids with the same side always fit together, because they start at the origin of
    the coordinate system. At most 1,000,000 cells are possible.
    """
    area = area_of(context, layer, extent, crs)
    amount = ((area.east - area.west) / side / 1.5 + 2) * (
        (area.north - area.south) / side / math.sqrt(3) + 2
    )
    check_amount(amount, "cells")
    ws = Workspace.of(context)
    cell = sql.SQL("h.geom")
    return ws.create_vector(
        sql.SQL(
            'SELECT {} AS geom, h.i AS "column", h.j AS "row"'
            " FROM ST_HexagonGrid({}, {}) AS h"
            " WHERE ST_Intersects(h.geom, {}) AND {} ORDER BY h.j, h.i"
        ).format(
            transformed(cell, area.metric, area.srid),
            number(side),
            area.box,
            area.box,
            _touching(context, layer, area.metric, cell, only_at_features),
        ),
        srid=area.srid,
        name=result_name(layer, "hexagons"),
    )


def lattice(
    context: RunContext,
    layer: Vector | None,
    area: Area,
    start: tuple[float, float],
    spacing: tuple[float, float],
    inset: float,
    only_at_features: bool,
) -> Vector:
    """Create points at a spacing, up to the edge of the area minus the inset."""
    if start[0] > area.east - inset or start[1] > area.north - inset:
        raise ToolError("The area is too small for this spacing")
    columns = math.floor((area.east - inset - start[0]) / spacing[0] + 1e-9)
    rows = math.floor((area.north - inset - start[1]) / spacing[1] + 1e-9)
    if columns < 0 or rows < 0:
        raise ToolError("The area is too small for this spacing")
    check_amount((columns + 1.0) * (rows + 1.0), "points")
    point = sql.SQL(
        "ST_SetSRID(ST_MakePoint({} + c.n * {}, {} + r.n * {}), {})"
    ).format(
        number(start[0]),
        number(spacing[0]),
        number(start[1]),
        number(spacing[1]),
        sql.Literal(area.metric),
    )
    return Workspace.of(context).create_vector(
        sql.SQL(
            'SELECT {} AS geom, c.n + 1 AS "column", r.n + 1 AS "row"'
            " FROM generate_series(0, {}) AS r(n)"
            " CROSS JOIN generate_series(0, {}) AS c(n) WHERE {} ORDER BY r.n, c.n"
        ).format(
            transformed(point, area.metric, area.srid),
            sql.Literal(rows),
            sql.Literal(columns),
            _touching(context, layer, area.metric, point, only_at_features),
        ),
        srid=area.srid,
        name=result_name(layer, "points"),
    )


@tools.tool(
    "point_grid",
    "Point grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("width", "number", minimum=0.001, help="Metres from west to east"),
        Param("height", "number", minimum=0.001, help="Metres from south to north"),
        EXTENT,
        CRS,
        TOUCHING,
    ],
)
def point_grid(
    context: RunContext,
    layer: Vector | None,
    width: float,
    height: float,
    extent: Extent | None,
    crs: int | str | None,
    only_at_features: bool,
) -> Vector:
    """Create the centres of the cells of a rectangular grid.

    The first point is half a cell away from the south-west corner. Centres beyond the
    edge are left out. The fields ``column`` and ``row`` are counted from 1.
    """
    area = area_of(context, layer, extent, crs)
    start = (area.west + width / 2, area.south + height / 2)
    return lattice(context, layer, area, start, (width, height), 0, only_at_features)


@tools.tool(
    "line_grid",
    "Line grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("width", "number", minimum=0.001, help="Metres between vertical lines"),
        Param(
            "height", "number", minimum=0.001, help="Metres between horizontal lines"
        ),
        EXTENT,
        CRS,
        ROUND,
    ],
)
def line_grid(
    context: RunContext,
    layer: Vector | None,
    width: float,
    height: float,
    extent: Extent | None,
    crs: int | str | None,
    round_start: bool,
) -> Vector:
    """Create horizontal and vertical lines over a layer or an extent.

    The field ``direction`` tells them apart, and ``coordinate`` has the easting or
    northing of the line in the coordinate system used for measuring.
    """
    area = area_of(context, layer, extent, crs)
    west, south = area.west, area.south
    if round_start:
        west = math.floor(west / width) * width
        south = math.floor(south / height) * height
    columns = _steps(area.east - west, width)
    rows = _steps(area.north - south, height)
    check_amount(columns + rows + 2, "lines")
    east, north = west + columns * width, south + rows * height
    # in another coordinate system the lines are curved
    longest = max(east - west, north - south) * (
        2 if area.srid == area.metric else 1 / 50
    )
    line = transformed(
        sql.SQL("ST_Segmentize(ST_SetSRID(l.geom, {}), {})").format(
            sql.Literal(area.metric), number(longest)
        ),
        area.metric,
        area.srid,
    )
    return Workspace.of(context).create_vector(
        sql.SQL(
            "SELECT {line} AS geom, l.direction, l.coordinate FROM ("
            "SELECT 'vertical' AS direction, v.x AS coordinate, ST_MakeLine("
            "ST_MakePoint(v.x, {south}), ST_MakePoint(v.x, {north})) AS geom"
            " FROM (SELECT {west} + i.n * {width} AS x"
            " FROM generate_series(0, {columns}) AS i(n)) AS v"
            " UNION ALL SELECT 'horizontal', h.y, ST_MakeLine("
            "ST_MakePoint({west}, h.y), ST_MakePoint({east}, h.y))"
            " FROM (SELECT {south} + i.n * {height} AS y"
            " FROM generate_series(0, {rows}) AS i(n)) AS h"
            ") AS l ORDER BY l.direction, l.coordinate"
        ).format(
            line=line,
            west=number(west),
            south=number(south),
            east=number(east),
            north=number(north),
            width=number(width),
            height=number(height),
            columns=sql.Literal(columns),
            rows=sql.Literal(rows),
        ),
        srid=area.srid,
        name=result_name(layer, "lines"),
    )


_MOST_VERTICES = 5_000_000
"""Most vertices of all lines of a graticule together."""


@tools.tool(
    "graticule",
    "Graticule",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param(
            "interval",
            "number",
            1.0,
            minimum=0.0001,
            maximum=90,
            help="Degrees between the lines",
        ),
        EXTENT,
        Param(
            "crs",
            "crs",
            None,
            help="Coordinate system of the result. Empty: that of the layer, or"
            " EPSG:4326 if there is only an extent",
        ),
    ],
)
def graticule(
    context: RunContext,
    layer: Vector | None,
    interval: float,
    extent: Extent | None,
    crs: int | str | None,
) -> Vector:
    """Create lines of equal latitude and longitude over a layer or an extent.

    New fields: ``direction`` (meridian or parallel), ``degrees`` and ``label``.
    """
    ws = Workspace.of(context)
    srid = layer.srid if layer is not None else 4326
    if crs is not None:
        srid = srid_of(ws, crs)
    source = _source(ws, layer, extent, 4326)
    west, south, east, north = _bounds(ws, source, 4326)
    first_x, last_x = (
        max(math.ceil(-180 / interval), math.floor(west / interval + 1e-9)),
        min(math.floor(180 / interval), math.ceil(east / interval - 1e-9)),
    )
    # Web Mercator ends at 85.05 degrees
    first_y, last_y = (
        max(math.ceil(-85 / interval), math.floor(south / interval + 1e-9)),
        min(math.floor(85 / interval), math.ceil(north / interval - 1e-9)),
    )
    if last_x <= first_x or last_y <= first_y:
        raise ToolError("The interval is too large for this area")
    check_amount(last_x - first_x + last_y - first_y + 2, "lines")
    step = min(interval / 10, 0.5)
    vertices = 2 * (last_x - first_x + 1) * (last_y - first_y + 1) * interval / step
    if vertices > _MOST_VERTICES:
        raise ToolError(
            "The lines would be too detailed for such a large area; choose a larger"
            " interval"
        )
    label: LiteralString = (
        "trim(trailing '.' FROM to_char(abs(l.degrees)::numeric, 'FM990.9999')) || '°'"
        " || CASE WHEN l.degrees = 0 THEN '' WHEN l.direction = 'meridian'"
        " THEN CASE WHEN l.degrees > 0 THEN 'E' ELSE 'W' END"
        " WHEN l.degrees > 0 THEN 'N' ELSE 'S' END"
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT {line} AS geom, l.direction, l.degrees, {label} AS label FROM ("
            "SELECT 'meridian' AS direction, v.x AS degrees, ST_MakeLine("
            "ST_MakePoint(v.x, {south}), ST_MakePoint(v.x, {north})) AS geom"
            " FROM (SELECT round((i.n * {interval})::numeric, 9)::double precision AS x"
            " FROM generate_series({first_x}, {last_x}) AS i(n)) AS v"
            " UNION ALL SELECT 'parallel', h.y, ST_MakeLine("
            "ST_MakePoint({west}, h.y), ST_MakePoint({east}, h.y))"
            " FROM (SELECT round((i.n * {interval})::numeric, 9)::double precision AS y"
            " FROM generate_series({first_y}, {last_y}) AS i(n)) AS h"
            ") AS l ORDER BY l.direction, l.degrees"
        ).format(
            line=transformed(
                sql.SQL("ST_Segmentize(ST_SetSRID(l.geom, 4326), {})").format(
                    number(step)
                ),
                4326,
                srid,
            ),
            label=sql.SQL(label),
            interval=number(interval),
            first_x=sql.Literal(first_x),
            last_x=sql.Literal(last_x),
            first_y=sql.Literal(first_y),
            last_y=sql.Literal(last_y),
            west=number(first_x * interval),
            east=number(last_x * interval),
            south=number(first_y * interval),
            north=number(last_y * interval),
        ),
        srid=srid,
        name=result_name(layer, "graticule"),
    )


WORLD = 20037508.342789244
"""Half the width of the web map, in its metres."""


@tools.tool(
    "map_tile_grid",
    "Map tile grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("zoom", "integer", 10, minimum=0, maximum=24, help="Zoom level"),
        EXTENT,
        Param("crs", "crs", 3857, help="Coordinate system of the result"),
        TOUCHING,
    ],
)
def map_tile_grid(
    context: RunContext,
    layer: Vector | None,
    zoom: int,
    extent: Extent | None,
    crs: int | str,
    only_at_features: bool,
) -> Vector:
    """Create the outlines of web map tiles over a layer or an extent.

    New fields: ``z`` (zoom level), ``x`` (from west), ``y`` (from north) and ``tile``,
    such as 10/557/364.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    bounds = _bounds(ws, _source(ws, layer, extent, WEB_SRID), WEB_SRID)
    tiles = 2**zoom
    size = 2 * WORLD / tiles

    def limits(low: float, high: float) -> tuple[int, int]:
        """Return the tiles between two distances from the first edge."""
        first = min(max(math.floor(low / size), 0), tiles - 1)
        last = min(max(math.ceil(high / size) - 1, first), tiles - 1)
        return first, last

    west, east = limits(bounds[0] + WORLD, bounds[2] + WORLD)
    north, south = limits(WORLD - bounds[3], WORLD - bounds[1])
    check_amount((east - west + 1) * (south - north + 1), "tiles")
    tile = sql.SQL("ST_TileEnvelope({}, x.n, y.n)").format(sql.Literal(zoom))
    return ws.create_vector(
        sql.SQL(
            "SELECT {tile} AS geom, {z} AS z, x.n AS x, y.n AS y,"
            " concat({z}::text, '/', x.n, '/', y.n) AS tile"
            " FROM generate_series({north}, {south}) AS y(n)"
            " CROSS JOIN generate_series({west}, {east}) AS x(n)"
            " WHERE {only} ORDER BY y.n, x.n"
        ).format(
            tile=transformed(tile, WEB_SRID, srid),
            z=sql.Literal(zoom),
            west=sql.Literal(west),
            east=sql.Literal(east),
            north=sql.Literal(north),
            south=sql.Literal(south),
            only=_touching(context, layer, WEB_SRID, tile, only_at_features),
        ),
        srid=srid,
        name=result_name(layer, "tiles"),
    )
