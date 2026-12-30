"""Vector geometry: measures (M values) from known points, and ranges of heights."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._relations import count, fetch
from mapviewer.library._shapes import (
    RESULT,
    added_fields,
    check_type,
    metric_of,
    number,
    numeric_field,
    reshape,
    transformed,
)
from mapviewer.library.vector_dimensions import require_values
from mapviewer.library.vector_routes import stored_parts
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

_LINE: LiteralString = "ST_GeometryN(l.geom, 1)"
_POINT: LiteralString = "ST_Force2D(ST_GeometryN(ST_CollectionExtract({geom}, 1), 1))"


@tools.tool(
    "segments_by_elevation_range",
    "Segments by elevation range",
    inputs=[Port("layer", "vector", help="Line layer with heights (Z values)")],
    outputs=[RESULT],
    params=[
        Param("lowest", "number", help="In the units of the heights"),
        Param("highest", "number", help="In the units of the heights"),
    ],
)
def segments_by_elevation_range(
    context: RunContext, layer: Vector, lowest: float, highest: float
) -> Vector:
    """Cut out the parts of lines between two heights.

    Lines are cut where they reach a height, also between two vertices. Lines without
    such a part are left out.
    """
    if highest <= lowest:
        raise ToolError("The highest height must be greater than the lowest")
    check_type(layer, "line")
    require_values(context, layer, "Z")
    return reshape(
        context,
        layer,
        "segments",
        "ST_CollectionExtract(ST_LocateBetweenElevations("
        "ST_CollectionExtract({g}, 2), {lowest}, {highest}), 2)",
        lowest=lowest,
        highest=highest,
    )


@tools.tool(
    "interpolate_measure_at_points",
    "Interpolate measure at points",
    inputs=[
        Port("points", "vector", help="Point layer"),
        Port("lines", "vector", help="Line layer with measures (M values)"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0,
            help="Metres; points farther away from all lines get empty fields",
        )
    ],
)
def interpolate_measure_at_points(
    context: RunContext, points: Vector, lines: Vector, maximum_distance: float | None
) -> Vector:
    """Read the measure of the nearest line at each point.

    This gives for example the kilometre of a road at the place of an accident. New
    fields: ``measure``, at the place of the line that is nearest to the point,
    ``line_id`` and ``offset``, the metres between the point and the line. Measures
    between two vertices are interpolated. For points with several parts the first one
    is used.
    """
    check_type(points, "point")
    check_type(lines, "line")
    require_values(context, lines, "M")
    ws = Workspace.of(context)
    metric = metric_of(context, lines)
    parts = stored_parts(ws, lines, metric)
    attributes, names = ws.attributes(points, "a")
    limit: sql.Composable = sql.SQL("true")
    if maximum_distance is not None:
        limit = sql.SQL("ST_DWithin(l.geom, q.geom, {})").format(
            number(maximum_distance)
        )
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {attributes} {fields} FROM {points} AS a"
            " CROSS JOIN LATERAL (SELECT {point} AS geom) AS q LEFT JOIN LATERAL ("
            "SELECT l.line, ST_Distance(l.geom, q.geom) AS distance,"
            " ST_InterpolatePoint({line}, q.geom) AS measure"
            " FROM {parts} AS l WHERE {limit}"
            " ORDER BY l.geom <-> q.geom, l.fid LIMIT 1) AS s ON true"
        ).format(
            attributes=attributes,
            fields=added_fields(
                names,
                {"measure": "s.measure", "line_id": "s.line", "offset": "s.distance"},
                {},
            ),
            points=ws.relation(points),
            point=sql.SQL(_POINT).format(
                geom=transformed(sql.Identifier("a", "geom"), points.srid, metric)
            ),
            line=sql.SQL(_LINE),
            parts=ws.relation(parts),
            limit=limit,
        ),
        srid=points.srid,
        name=f"{points.name} measured",
        context=context,
    )


@tools.tool(
    "calibrate_measures",
    "Calibrate measures",
    inputs=[
        Port("lines", "vector", help="Line layer"),
        Port("points", "vector", help="Points whose measure is known"),
    ],
    outputs=[RESULT],
    params=[
        Param("measure_field", "field", help="Field of the points with the measure"),
        Param(
            "maximum_distance",
            "number",
            10.0,
            minimum=0,
            help="Metres; points farther away from the lines are not used",
        ),
        Param(
            "ends",
            "choice",
            "extended",
            choices=("extended", "cut off"),
            help="What happens before the first and after the last point: the measures"
            " go on evenly, or the line is cut off there",
        ),
        Param(
            "line_field",
            "field",
            None,
            help="Field of the lines with their name or number. Empty: a point belongs"
            " to the nearest line",
        ),
        Param(
            "point_line_field",
            "field",
            None,
            help="Field of the points that names their line; compared as text",
        ),
    ],
)
def calibrate_measures(
    context: RunContext,
    lines: Vector,
    points: Vector,
    measure_field: str,
    maximum_distance: float,
    ends: str,
    line_field: str | None,
    point_line_field: str | None,
) -> Vector:
    """Fit the measures of lines to points where they are known, such as milestones.

    Between two points the measures change evenly along the line. The line gets a vertex
    at each point. Every line needs two points at least; others are left out. The field
    ``calibration_points`` has their number. Points at the same place of a line count as
    one, with the mean of their measures.

    Lines with several parts are measured part after part. Measures that are there
    already are replaced.
    """
    check_type(lines, "line")
    check_type(points, "point")
    ws = Workspace.of(context)
    if (line_field is None) != (point_line_field is None):
        raise ToolError("Choose the field with the line of both layers, or of none")
    same: sql.Composable = sql.SQL("true")
    if point_line_field is not None:
        ws.column(points, point_line_field)
        same = sql.SQL("l.route = {}::text").format(identifier("a", point_line_field))
    measured = numeric_field(ws, points, "a", measure_field)
    metric = metric_of(context, lines)
    parts = stored_parts(ws, lines, metric, line_field)
    # Known places along the lines, and the stretches between them.
    known = sql.SQL(
        "known AS (SELECT s.line, avg(s.at) AS at, avg(s.m) AS m"
        " FROM (SELECT p.line, p.at, {measure} AS m FROM {points} AS a"
        " CROSS JOIN LATERAL (SELECT {point} AS geom) AS q CROSS JOIN LATERAL ("
        "SELECT l.line, l.start + l.length * ST_LineLocatePoint({line}, q.geom) AS at"
        " FROM {parts} AS l WHERE ST_DWithin(l.geom, q.geom, {limit}) AND {same}"
        " ORDER BY l.geom <-> q.geom, l.fid LIMIT 1) AS p) AS s"
        " WHERE s.m IS NOT NULL GROUP BY s.line, round(s.at::numeric, 3))"
    ).format(
        measure=measured,
        points=ws.relation(points),
        point=sql.SQL(_POINT).format(
            geom=transformed(sql.Identifier("a", "geom"), points.srid, metric)
        ),
        line=sql.SQL(_LINE),
        parts=ws.relation(parts),
        limit=number(maximum_distance),
        same=same,
    )
    attributes, names = ws.attributes(lines, "a")
    result = ws.create_vector(
        sql.SQL(
            "WITH {known}, spans AS (SELECT k.line, k.at, k.m, k.many,"
            " (k.next_m - k.m) / (k.next_at - k.at) AS rate,"
            " e.low, e.high FROM (SELECT o.line, o.at, o.m,"
            " lead(o.at) OVER w AS next_at, lead(o.m) OVER w AS next_m,"
            " lag(o.at) OVER w AS before, lead(o.at, 2) OVER w AS after,"
            " count(*) OVER (PARTITION BY o.line)::integer AS many"
            " FROM known AS o WINDOW w AS (PARTITION BY o.line ORDER BY o.at)) AS k"
            # Before the first and after the last point there are more stretches.
            " CROSS JOIN LATERAL (VALUES (k.at, k.next_at, true),"
            " (0, k.at, {extended} AND k.before IS NULL),"
            " (k.next_at, 1e300, {extended} AND k.after IS NULL)) AS e(low, high, used)"
            " WHERE k.next_at IS NOT NULL AND e.used),"
            " pieces AS (SELECT l.line, l.part, s.many, c.low, ST_AddMeasure("
            "ST_LineSubstring({line}, (c.low - l.start) / l.length,"
            " (c.high - l.start) / l.length),"
            " s.m + s.rate * (c.low - s.at), s.m + s.rate * (c.high - s.at)) AS geom"
            " FROM {parts} AS l JOIN spans AS s ON s.line = l.line"
            " CROSS JOIN LATERAL (SELECT greatest(l.start, s.low) AS low,"
            " least(l.start + l.length, s.high) AS high) AS c"
            " WHERE c.high - c.low > 1e-6),"
            " joined AS (SELECT p.line, p.part, p.many,"
            " ST_MakeLine(p.geom ORDER BY p.low) AS geom"
            " FROM pieces AS p GROUP BY p.line, p.part, p.many)"
            " SELECT a.fid, {back} AS geom {attributes} {fields}"
            " FROM {lines} AS a JOIN (SELECT j.line, j.many,"
            " ST_Collect(j.geom ORDER BY j.part) AS geom FROM joined AS j"
            " GROUP BY j.line, j.many) AS g ON g.line = a.fid"
        ).format(
            known=known,
            extended=sql.Literal(ends == "extended"),
            line=sql.SQL(_LINE),
            parts=ws.relation(parts),
            back=transformed(sql.Identifier("g", "geom"), metric, lines.srid),
            attributes=attributes,
            fields=added_fields(names, {"calibration_points": "g.many"}, {}),
            lines=ws.relation(lines),
        ),
        srid=lines.srid,
        name=f"{lines.name} calibrated",
        context=context,
    )
    [(used,)] = fetch(
        ws,
        sql.SQL("SELECT count(DISTINCT p.line) FROM {} AS p").format(
            ws.relation(parts)
        ),
    )
    if left := used - count(ws, result):
        context.log(
            f"{left} lines were left out, because fewer than two points are near them",
            "warning",
        )
    return result
