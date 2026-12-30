"""Vector creation: triangle grids, and the sheets of maps that have several pages."""

from __future__ import annotations

import math
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._relations import fetch
from mapviewer.library._shapes import (
    LINES,
    RESULT,
    added_fields,
    check_amount,
    check_type,
    in_system,
    metric_of,
    number,
    total,
    transformed,
)
from mapviewer.library.vector_grids import (
    AREA,
    CRS,
    EXTENT,
    TOUCHING,
    Extent,
    area_of,
    result_name,
)
from mapviewer.library.vector_routes import stored_parts
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools


def _at_features(
    context: RunContext, layer: Vector | None, srid: int, wanted: bool
) -> sql.Composable:
    """Return the condition that the cell ``c`` touches a feature, if that is wanted."""
    if not wanted:
        return sql.SQL("true")
    if layer is None:
        raise ToolError("Choose a layer to keep only what touches its features")
    ws = Workspace.of(context)
    return sql.SQL(
        "EXISTS (SELECT 1 FROM {} AS b WHERE ST_Intersects(b.geom, c.geom))"
    ).format(ws.relation(in_system(ws, layer, srid)))


@tools.tool(
    "triangle_grid",
    "Triangle grid",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("side", "number", minimum=0.001, help="Side of a cell, in metres"),
        EXTENT,
        CRS,
        TOUCHING,
    ],
)
def triangle_grid(
    context: RunContext,
    layer: Vector | None,
    side: float,
    extent: Extent | None,
    crs: int | str | None,
    only_at_features: bool,
) -> Vector:
    """Create cells over a layer or an extent that are triangles with equal sides.

    Every second triangle stands on its tip. The fields are ``column``, ``row`` and
    ``points_up``. Grids with the same side always fit together, because they start at
    the origin of the coordinate system. At most 1,000,000 cells are possible.
    """
    area = area_of(context, layer, extent, crs)
    height = side * math.sqrt(3) / 2
    # Column i starts at i half sides; its triangle is a whole side wide.
    first, last = math.floor(area.west / side * 2) - 1, math.ceil(area.east / side * 2)
    low, high = math.floor(area.south / height), math.floor(area.north / height)
    check_amount((last - first + 1.0) * (high - low + 1.0), "cells")

    def corner(step: LiteralString, level: LiteralString) -> sql.Composed:
        # From whole numbers, so that neighbours have exactly the same corners.
        return sql.SQL("ST_MakePoint(({}) * {}, ({}) * {})").format(
            sql.SQL(step), number(side / 2), sql.SQL(level), number(height)
        )

    ws = Workspace.of(context)
    return ws.create_vector(
        sql.SQL(
            'SELECT {cell} AS geom, c.i AS "column", c.j AS "row",'
            " c.up AS points_up FROM (SELECT t.i, t.j, t.up,"
            " ST_SetSRID(ST_MakePolygon(ST_MakeLine(CASE WHEN t.up"
            " THEN ARRAY[{a}, {b}, {top}, {a}] ELSE ARRAY[{c}, {tip}, {d}, {c}]"
            " END)), {metric}) AS geom FROM (SELECT x.i, y.j,"
            " (x.i + y.j) %% 2 = 0 AS up"
            " FROM generate_series({low}::bigint, {high}::bigint) AS y(j)"
            " CROSS JOIN generate_series({first}::bigint, {last}::bigint) AS x(i))"
            " AS t) AS c WHERE ST_Intersects(c.geom, {box}) AND {touching}"
            " ORDER BY c.j, c.i"
        ).format(
            cell=transformed(sql.Identifier("c", "geom"), area.metric, area.srid),
            a=corner("t.i", "t.j"),
            b=corner("t.i + 2", "t.j"),
            top=corner("t.i + 1", "t.j + 1"),
            c=corner("t.i", "t.j + 1"),
            d=corner("t.i + 2", "t.j + 1"),
            tip=corner("t.i + 1", "t.j"),
            metric=sql.Literal(area.metric),
            low=sql.Literal(low),
            high=sql.Literal(high),
            first=sql.Literal(first),
            last=sql.Literal(last),
            box=area.box,
            touching=_at_features(context, layer, area.metric, only_at_features),
        ),
        srid=area.srid,
        name=result_name(layer, "triangles"),
    )


# --- maps with several sheets

SCALE = Param(
    "scale", "number", 5000.0, minimum=1, help="5000 for a map in the scale 1 : 5000"
)
WIDTH = Param(
    "width", "number", 270.0, minimum=1, help="Of the map on a sheet, in millimetres"
)
HEIGHT = Param(
    "height", "number", 180.0, minimum=1, help="Of the map on a sheet, in millimetres"
)
OVERLAP = Param(
    "overlap",
    "number",
    5.0,
    minimum=0,
    maximum=90,
    help="Percent of a sheet that is on the next one too",
)


def _letters(value: sql.Composable) -> sql.Composable:
    """Return a number as letters, like the columns of a spreadsheet: A, Z, AA."""
    return sql.SQL(
        "((CASE WHEN {v} > 702 THEN chr(65 + ((({v} - 703) / 676) %% 26)::integer)"
        " ELSE '' END) || (CASE WHEN {v} > 26"
        " THEN chr(65 + ((({v} - 27) / 26) %% 26)::integer) ELSE '' END)"
        " || chr(65 + (({v} - 1) %% 26)::integer))"
    ).format(v=value)


@tools.tool(
    "map_sheet_index",
    "Map sheet index",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        SCALE,
        WIDTH,
        HEIGHT,
        OVERLAP,
        Param(
            "numbering",
            "choice",
            "1, 2, 3",
            choices=("1, 2, 3", "A1, B1, C1"),
            help="Numbers from the north-west corner, row by row, or a letter for the"
            " column and a number for the row",
        ),
        EXTENT,
        CRS,
        TOUCHING,
    ],
)
def map_sheet_index(
    context: RunContext,
    layer: Vector | None,
    scale: float,
    width: float,
    height: float,
    overlap: float,
    numbering: str,
    extent: Extent | None,
    crs: int | str | None,
    only_at_features: bool,
) -> Vector:
    """Divide an area into the sheets of a map series.

    The size of a sheet on the ground follows from the scale and the size of the map on
    paper. There are as few sheets as possible, and the area lies in their middle.

    The field ``sheet`` has the name of the sheet; ``column`` and ``row`` are counted
    from the north-west corner. ``north``, ``east``, ``south`` and ``west`` have the
    names of the sheets next to it, to print them at the border, and are empty if there
    is none.
    """
    area = area_of(context, layer, extent, crs)
    sizes = width / 1000 * scale, height / 1000 * scale
    steps = tuple(size * (1 - overlap / 100) for size in sizes)
    lengths = area.east - area.west, area.north - area.south
    counts = [
        max(0, math.ceil((length - size) / step - 1e-9)) + 1
        for length, size, step in zip(lengths, sizes, steps, strict=True)
    ]
    check_amount(float(counts[0]) * counts[1], "sheets")
    used = [
        size + (count - 1) * step
        for size, step, count in zip(sizes, steps, counts, strict=True)
    ]
    west = (area.west + area.east - used[0]) / 2
    north = (area.south + area.north + used[1]) / 2
    name = sql.SQL("row_number() OVER (ORDER BY c.r, c.q)::text")
    if numbering != "1, 2, 3":
        name = sql.SQL("{} || c.r").format(_letters(sql.SQL("c.q")))
    ws = Workspace.of(context)
    return ws.create_vector(
        sql.SQL(
            "WITH cells AS (SELECT s.q, s.r, ST_MakeEnvelope(s.x, s.y - {height},"
            " s.x + {width}, s.y, {metric}) AS geom FROM (SELECT c.q, r.r,"
            " {west} + (c.q - 1) * {right} AS x, {north} - (r.r - 1) * {down} AS y"
            " FROM generate_series(1, {columns}) AS c(q)"
            " CROSS JOIN generate_series(1, {rows}) AS r(r)) AS s),"
            " sheets AS (SELECT c.q, c.r, c.geom, {name} AS name FROM cells AS c"
            " WHERE {touching})"
            ' SELECT {sheet} AS geom, s.name AS sheet, s.q AS "column", s.r AS "row",'
            " n.name AS north, e.name AS east, o.name AS south, w.name AS west"
            " FROM sheets AS s"
            " LEFT JOIN sheets AS n ON n.q = s.q AND n.r = s.r - 1"
            " LEFT JOIN sheets AS e ON e.q = s.q + 1 AND e.r = s.r"
            " LEFT JOIN sheets AS o ON o.q = s.q AND o.r = s.r + 1"
            " LEFT JOIN sheets AS w ON w.q = s.q - 1 AND w.r = s.r ORDER BY s.r, s.q"
        ).format(
            width=number(sizes[0]),
            height=number(sizes[1]),
            west=number(west),
            north=number(north),
            right=number(steps[0]),
            down=number(steps[1]),
            columns=sql.Literal(counts[0]),
            rows=sql.Literal(counts[1]),
            metric=sql.Literal(area.metric),
            name=name,
            touching=_at_features(context, layer, area.metric, only_at_features),
            sheet=transformed(sql.Identifier("s", "geom"), area.metric, area.srid),
        ),
        srid=area.srid,
        name=result_name(layer, "sheets"),
    )


@tools.tool(
    "strip_map_index",
    "Strip map index",
    inputs=[LINES],
    outputs=[RESULT],
    params=[SCALE, WIDTH, HEIGHT, OVERLAP],
)
def strip_map_index(
    context: RunContext,
    layer: Vector,
    scale: float,
    width: float,
    height: float,
    overlap: float,
) -> Vector:
    """Create sheets that follow a line, such as a road, a river or a pipeline.

    Every sheet shows a piece of the line that is as long as the sheet is wide, less the
    overlap, and is turned so that the piece runs from left to right.

    The attributes are copied. The field ``sheet`` has the number of the sheet along the
    line, ``start`` and ``end`` the metres from the start of the line, and ``angle`` the
    degrees by which the map has to be turned counter-clockwise, so that the line runs
    to the right. ``outside`` has the metres of the piece that do not fit on the sheet:
    use a smaller scale or a larger height if the line bends too much.
    """
    check_type(layer, "line")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    long, high = width / 1000 * scale, height / 1000 * scale
    step = long * (1 - overlap / 100)
    check_amount(total(ws, layer, metric, "ST_Length({g})") / step, "sheets")
    parts = stored_parts(ws, layer, metric)
    attributes, names = ws.attributes(layer, "a")
    result = ws.create_vector(
        sql.SQL(
            "SELECT {sheet} AS geom {attributes} {fields} FROM ("
            "SELECT p.*, row_number() OVER (PARTITION BY p.line"
            " ORDER BY p.part, p.number)::integer AS sheet,"
            " ST_Length(ST_Difference(p.geom, p.frame)) AS outside FROM ("
            "SELECT m.line, m.part, m.number, m.start, m.finish, m.geom, m.turn,"
            # The sheet lies around the piece as it is when it runs to the right.
            " ST_Rotate(ST_SetSRID(ST_MakeEnvelope(m.x - {long} / 2, m.y - {high} / 2,"
            " m.x + {long} / 2, m.y + {high} / 2), {metric}), m.turn,"
            " ST_StartPoint(m.geom)) AS frame FROM ("
            "SELECT q.*, (ST_XMin(q.level) + ST_XMax(q.level)) / 2 AS x,"
            " (ST_YMin(q.level) + ST_YMax(q.level)) / 2 AS y FROM ("
            "SELECT o.*, ST_Rotate(o.geom, -o.turn, ST_StartPoint(o.geom)) AS level"
            " FROM (SELECT l.line, l.part, i.number, l.start + c.low AS start,"
            " l.start + c.high AS finish, g.geom, CASE"
            # A piece that comes back to its start has no direction.
            " WHEN ST_Distance(ST_StartPoint(g.geom), ST_EndPoint(g.geom)) > 0.001"
            " THEN pi() / 2 - ST_Azimuth(ST_StartPoint(g.geom), ST_EndPoint(g.geom))"
            " ELSE 0 END AS turn"
            " FROM {parts} AS l CROSS JOIN LATERAL generate_series(0,"
            " greatest(0, ceil((l.length - {long}) / {step} - 1e-9))::integer)"
            " AS i(number) CROSS JOIN LATERAL (SELECT i.number * {step} AS low,"
            " least(l.length, i.number * {step} + {long}) AS high) AS c"
            " CROSS JOIN LATERAL (SELECT ST_Force2D(ST_LineSubstring("
            "ST_GeometryN(l.geom, 1), c.low / l.length, c.high / l.length)) AS geom)"
            " AS g) AS o) AS q) AS m) AS p) AS s JOIN {layer} AS a ON a.fid = s.line"
            " ORDER BY s.line, s.sheet"
        ).format(
            sheet=transformed(sql.Identifier("s", "frame"), metric, layer.srid),
            attributes=attributes,
            fields=added_fields(
                names,
                {
                    "sheet": "s.sheet",
                    "start": "s.start",
                    "end": "s.finish",
                    "angle": "CASE WHEN s.turn > 0 THEN 360 - degrees(s.turn)"
                    " ELSE 0 - degrees(s.turn) END",
                    "outside": "CASE WHEN s.outside > 0.001 THEN s.outside ELSE 0 END",
                },
                {},
            ),
            long=number(long),
            high=number(high),
            step=number(step),
            metric=sql.Literal(metric),
            parts=ws.relation(parts),
            layer=ws.relation(layer),
        ),
        srid=layer.srid,
        name=f"{layer.name} sheets",
        context=context,
    )
    outside = identifier("s", unique_name("outside", {"fid", "geom", *names}))
    [(cut,)] = fetch(
        ws,
        sql.SQL("SELECT count(*) FROM {} AS s WHERE {} > 0").format(
            ws.relation(result), outside
        ),
    )
    if cut:
        context.log(f"On {cut} sheets a part of the line is outside", "warning")
    return result
