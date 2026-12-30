"""Vector geometry: join, cut, extend and create lines."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._shapes import (
    GROUP,
    LINES,
    PART,
    POINTS,
    RESULT,
    STATIONS,
    added_fields,
    aggregate,
    check_amount,
    check_type,
    direction_at,
    explode,
    in_system,
    metric_of,
    number,
    reshape,
    reshape_parts,
    total,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


@tools.tool(
    "merge_lines",
    "Merge lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "field",
            "field",
            None,
            help="Field of the layer: only lines with the same value are joined",
        ),
        Param(
            "keep_direction",
            "boolean",
            False,
            help="Only join lines that run in the same direction",
        ),
    ],
)
def merge_lines(
    context: RunContext, layer: Vector, field: str | None, keep_direction: bool
) -> Vector:
    """Join lines that touch at their ends into longer ones.

    Lines are joined where exactly two of them meet; crossings and forks stay ends.
    Every joined line becomes a feature. Only the chosen field is kept, and
    ``count`` has the number of features with that value.
    """
    check_type(layer, "line")
    return aggregate(
        context,
        layer,
        "merged",
        "ST_LineMerge(ST_CollectionExtract(ST_Collect({g}), 2), {directed})",
        field=field,
        single=True,
        directed=keep_direction,
    )


@tools.tool("explode_lines", "Explode lines", inputs=[LINES], outputs=[RESULT])
def explode_lines(context: RunContext, layer: Vector) -> Vector:
    """Make every segment, from one vertex to the next, its own line.

    The fields ``part`` and ``segment`` have its position, counted from 1. Use
    "Polygons to lines" first for polygons.
    """
    return explode(
        context,
        layer,
        "segments",
        "s.geom",
        kind="line",
        joins="CROSS JOIN LATERAL ST_DumpSegments("
        "CASE WHEN ST_GeometryType({p}) = 'ST_LineString' THEN {p} END) AS s",
        fields={"part": PART, "segment": "s.path[array_length(s.path, 1)]"},
        order="s.path",
    )


@tools.tool(
    "extend_lines",
    "Extend lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("start", "number", 0.0, minimum=0, help="Metres added before the start"),
        Param("end", "number", 0.0, minimum=0, help="Metres added after the end"),
    ],
)
def extend_lines(
    context: RunContext, layer: Vector, start: float, end: float
) -> Vector:
    """Lengthen lines in the direction of their first or last segment.

    Every part of a line with several parts is lengthened.
    """
    if start == 0 and end == 0:
        raise ToolError("Enter a length for the start or the end")
    return reshape_parts(
        context,
        layer,
        "extended",
        "line",
        "ST_LineExtend({p}, {end}, {start})",
        metric=True,
        start=start,
        end=end,
    )


@tools.tool(
    "line_substring",
    "Line substring",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("start", "number", 0.0, minimum=0, help="Where the piece starts"),
        Param(
            "end",
            "number",
            None,
            minimum=0,
            help="Where the piece ends; the end of the line if empty",
        ),
        Param(
            "unit",
            "choice",
            "metres",
            choices=("metres", "percent"),
            help="Distance from the start of the line, or share of its length",
        ),
    ],
)
def line_substring(
    context: RunContext, layer: Vector, start: float, end: float | None, unit: str
) -> Vector:
    """Cut a piece out of each line, between two distances from its start.

    Lines that end before the piece starts are left out. Each part of a line with
    several parts is measured by itself.
    """
    if end is not None and end <= start:
        raise ToolError("The end must be greater than the start")
    if unit == "percent" and max(start, end or 0) > 100:
        raise ToolError("Percentages must be at most 100")
    fraction = "{} / nullif(ST_Length(d.geom), 0)" if unit == "metres" else "{} / 100"
    first = sql.SQL(fraction).format(number(start))
    last: sql.Composable = sql.SQL("1")
    if end is not None:
        last = sql.SQL("least(1, {})").format(sql.SQL(fraction).format(number(end)))
    return reshape_parts(
        context,
        layer,
        "pieces",
        "line",
        "CASE WHEN {first} < 1 THEN ST_LineSubstring({p}, {first}, {last}) END",
        metric=True,
        first=first,
        last=last,
    )


@tools.tool(
    "split_lines_by_maximum_length",
    "Split lines by maximum length",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("length", "number", minimum=0.001, help="Longest piece, in metres"),
        Param(
            "equal",
            "boolean",
            False,
            help="Make all pieces of a line equally long, instead of a short last one",
        ),
    ],
)
def split_lines_by_maximum_length(
    context: RunContext, layer: Vector, length: float, equal: bool
) -> Vector:
    """Cut lines into pieces that are not longer than a length.

    The fields ``part`` and ``piece`` have the position, counted from 1. Each part of
    a line with several parts is cut by itself.
    """
    metric = metric_of(context, layer)
    whole = total(Workspace.of(context), layer, metric, "ST_Length({g})")
    check_amount(whole / length, "lines")
    return explode(
        context,
        layer,
        "pieces",
        "ST_LineSubstring({p}, i.n * c.step,"
        " CASE WHEN i.n = c.pieces - 1 THEN 1 ELSE (i.n + 1) * c.step END)",
        kind="line",
        joins="""
        CROSS JOIN LATERAL (SELECT nullif(ST_Length({p}), 0) AS length) AS l
        CROSS JOIN LATERAL (
          SELECT greatest(1, ceil(l.length / {length} - 1e-9))::integer AS pieces
        ) AS n
        CROSS JOIN LATERAL (
          SELECT n.pieces, CASE WHEN {equal} THEN 1::double precision / n.pieces
            ELSE {length} / l.length END AS step
        ) AS c
        CROSS JOIN LATERAL generate_series(0, c.pieces - 1) AS i(n)
        """,
        where="l.length > 0",
        fields={"part": PART, "piece": "i.n + 1"},
        order="i.n",
        metric=metric,
        length=length,
        equal=equal,
    )


@tools.tool(
    "split_lines_at_points",
    "Split lines at points",
    inputs=[
        Port("lines", "vector", help="Line layer"),
        Port("points", "vector", help="Point layer"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "tolerance",
            "number",
            1.0,
            minimum=0.001,
            help="Metres; points that are farther away from a line do not cut it",
        )
    ],
)
def split_lines_at_points(
    context: RunContext, lines: Vector, points: Vector, tolerance: float
) -> Vector:
    """Cut lines at the places nearest to points.

    A point cuts every line within the tolerance. Points at the ends of a line change
    nothing. The fields ``part`` and ``piece`` have the position, counted from 1.
    """
    check_type(lines, "line")
    check_type(points, "point")
    ws = Workspace.of(context)
    metric = metric_of(context, lines)
    cuts = in_system(ws, points, metric)
    return explode(
        context,
        lines,
        "pieces",
        "ST_LineSubstring({p}, s.f, s.t)",
        kind="line",
        joins="""
        CROSS JOIN LATERAL (
          SELECT c.f, lead(c.f) OVER (ORDER BY c.f) AS t,
            row_number() OVER (ORDER BY c.f)::integer AS piece
          FROM (
            SELECT 0::double precision AS f
            UNION SELECT 1::double precision
            UNION SELECT q.f FROM (
              SELECT CASE WHEN ST_GeometryType({p}) = 'ST_LineString'
                THEN ST_LineLocatePoint({p}, o.geom) END AS f
              FROM {points} AS b CROSS JOIN LATERAL ST_Dump(b.geom) AS o
              WHERE ST_DWithin(b.geom, {p}, {tolerance})
                AND ST_GeometryType(o.geom) = 'ST_Point'
                AND ST_DWithin(o.geom, {p}, {tolerance})
            ) AS q
            WHERE least(q.f, 1 - q.f) * ST_Length({p}) > 0.001
          ) AS c
        ) AS s
        """,
        where="s.t IS NOT NULL",
        fields={"part": PART, "piece": "s.piece"},
        order="s.f",
        metric=metric,
        points=ws.relation(cuts),
        tolerance=tolerance,
    )


@tools.tool(
    "node_lines", "Node lines", inputs=[LINES], outputs=[RESULT], params=[GROUP]
)
def node_lines(context: RunContext, layer: Vector, field: str | None) -> Vector:
    """Split lines where they cross or touch, so that they only meet at their ends.

    This prepares lines for a network or for "Polygonize". Parts that lie on top of
    each other appear once. Only the chosen field is kept; with a field, only lines
    with the same value split each other.
    """
    check_type(layer, "line")
    return aggregate(
        context,
        layer,
        "noded",
        "ST_Node(ST_CollectionExtract(ST_Collect({g}), 2))",
        field=field,
        single=True,
    )


@tools.tool(
    "points_to_path",
    "Points to path",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "order_field",
            "field",
            None,
            help="Field of the layer, such as a time or number; empty: order of the"
            " features",
        ),
        Param(
            "group_field",
            "field",
            None,
            help="Field of the layer: one line for each of its values",
        ),
        Param("close", "boolean", False, help="Return to the first point"),
    ],
)
def points_to_path(
    context: RunContext,
    layer: Vector,
    order_field: str | None,
    group_field: str | None,
    close: bool,
) -> Vector:
    """Connect points to a line, in the order of a field.

    Points without a value in that field come last. Groups with only one point are
    left out. The field ``points`` has the number of points.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    order: list[sql.Composable] = [sql.SQL("a.fid"), sql.SQL("d.path")]
    if order_field is not None:
        ws.column(layer, order_field)
        order.insert(0, identifier("a", order_field))
    key: sql.Composable = sql.SQL("")
    group: sql.Composable = sql.SQL("")
    names = []
    if group_field is not None:
        ws.column(layer, group_field)
        names.append(group_field)
        column = identifier("a", group_field)
        key = sql.SQL(", {} AS {}").format(column, identifier(group_field))
        group = sql.SQL("GROUP BY {0} ORDER BY {0}").format(column)
    line = sql.SQL("ST_MakeLine(d.geom ORDER BY {})").format(sql.SQL(", ").join(order))
    if close:
        line = sql.SQL(
            "CASE WHEN count(*) > 2 THEN ST_AddPoint({0}, ST_StartPoint({0}))"
            " ELSE {0} END"
        ).format(line)
    return ws.create_vector(
        sql.SQL(
            "SELECT CASE WHEN count(*) > 1 THEN {} END AS geom {} {}"
            " FROM {} AS a CROSS JOIN LATERAL ST_Dump(a.geom) AS d"
            " WHERE ST_GeometryType(d.geom) = 'ST_Point' {}"
        ).format(
            line,
            key,
            added_fields(names, {"points": "count(*)::integer"}, {}),
            ws.relation(layer),
            group,
        ),
        srid=layer.srid,
        name=f"{layer.name} path",
        context=context,
    )


@tools.tool(
    "transects",
    "Transects",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("spacing", "number", 100.0, minimum=0.001, help="Metres along the line"),
        Param(
            "length",
            "number",
            50.0,
            minimum=0.001,
            help="Metres on each side of the line",
        ),
        Param(
            "side",
            "choice",
            "both",
            choices=("both", "left", "right"),
            help="Seen in the direction of the line",
        ),
        Param(
            "angle",
            "number",
            90.0,
            minimum=1,
            maximum=179,
            help="Degrees between the line and the transect",
        ),
        Param("end", "boolean", False, help="Add a transect at the end of the line"),
    ],
)
def transects(
    context: RunContext,
    layer: Vector,
    spacing: float,
    length: float,
    side: str,
    angle: float,
    end: bool,
) -> Vector:
    """Create lines across a line at a fixed spacing.

    Transects run from left to right. The first one is at the start of the line; the
    field ``distance`` has the distance from there in metres. Each part of a line with
    several parts is measured by itself.
    """
    metric = metric_of(context, layer)
    whole = total(Workspace.of(context), layer, metric, "ST_Length({g})")
    check_amount(whole / spacing, "transects")
    return explode(
        context,
        layer,
        "transects",
        "ST_MakeLine("
        "ST_Translate(m.geom, -{left} * sin(m.a), -{left} * cos(m.a)),"
        " ST_Translate(m.geom, {right} * sin(m.a), {right} * cos(m.a)))",
        kind="line",
        joins=STATIONS
        + """
        CROSS JOIN LATERAL (
          SELECT ST_Force2D(ST_LineInterpolatePoint({p}, s.distance / l.length))
              AS geom,
            {direction} + radians({angle}) AS a
          WHERE ST_GeometryType({p}) = 'ST_LineString'
        ) AS m
        """,
        where="m.a IS NOT NULL",
        fields={"part": PART, "distance": "s.distance"},
        order="s.distance",
        metric=metric,
        direction=direction_at(
            sql.SQL("d.geom"), sql.SQL("s.distance"), sql.SQL("l.length")
        ),
        spacing=spacing,
        offset=0.0,
        end=end,
        left=0.0 if side == "right" else length,
        right=0.0 if side == "left" else length,
        angle=angle,
    )


@tools.tool(
    "shared_paths",
    "Shared paths",
    inputs=[
        Port("layer", "vector", help="Line layer"),
        Port("overlay", "vector", help="Line layer to compare with"),
    ],
    outputs=[RESULT],
)
def shared_paths(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Find the parts that the lines of two layers have in common.

    There is one feature for each pair of lines, with the fields of both; those of
    the overlay start with ``overlay_``. Only parts that lie exactly on top of each
    other are found, in any direction, so both layers should have the same coordinate
    system.
    """
    check_type(layer, "line")
    check_type(overlay, "line")
    ws = Workspace.of(context)
    other = in_system(ws, overlay, layer.srid)
    attributes, names = ws.attributes(layer, "a")
    more, _ = ws.attributes(other, "b", prefix="overlay_", taken=names)
    return ws.create_vector(
        sql.SQL(
            "SELECT s.geom {} {} FROM {} AS a JOIN {} AS b"
            " ON ST_Intersects(a.geom, b.geom)"
            " CROSS JOIN LATERAL (SELECT ST_CollectionExtract(ST_SharedPaths("
            "ST_CollectionExtract(ST_Force2D(a.geom), 2),"
            " ST_CollectionExtract(ST_Force2D(b.geom), 2)), 2)"
            " AS geom) AS s WHERE NOT ST_IsEmpty(s.geom) ORDER BY a.fid, b.fid"
        ).format(attributes, more, ws.relation(layer), ws.relation(other)),
        srid=layer.srid,
        name=f"{layer.name} shared paths",
        context=context,
    )


@tools.tool(
    "geodesic_line",
    "Geodesic line",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "interval",
            "number",
            10_000.0,
            minimum=1,
            help="Longest segment of the result, in metres",
        )
    ],
)
def geodesic_line(context: RunContext, layer: Vector, interval: float) -> Vector:
    """Bend lines along the shortest way on the globe, by adding vertices.

    Useful for long connections such as flights. The original vertices stay.
    """
    ws = Workspace.of(context)
    check_type(layer, "line")
    length = total(ws, layer, 4326, "ST_Length({g}::geography)")
    check_amount(length / interval, "vertices")
    return reshape(
        context,
        layer,
        "geodesic",
        "{line}",
        line=transformed(
            sql.SQL("ST_Segmentize({}::geography, {})::geometry").format(
                transformed(sql.Identifier("a", "geom"), layer.srid, 4326),
                number(interval),
            ),
            4326,
            layer.srid,
        ),
    )


@tools.tool(
    "connect_points_by_table",
    "Connect points by table",
    inputs=[
        POINTS,
        Port("connections", "table", help="Table with one row for each line"),
    ],
    outputs=[RESULT],
    params=[
        Param("point_id", "field", help="Field of the point layer that names a point"),
        Param("from_field", "field", help="Field of the connections: the start point"),
        Param("to_field", "field", help="Field of the connections: the end point"),
    ],
)
def connect_points_by_table(
    context: RunContext,
    layer: Vector,
    connections: Table,
    point_id: str,
    from_field: str,
    to_field: str,
) -> Vector:
    """Create a line for each row of a table that names a start and an end point.

    The lines have the fields of the table. Ids are compared as text, so 1 and 1.0
    are different. Rows with an unknown point are left out. If several points have
    the same id, the first one is used.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    for data, field in (
        (layer, point_id),
        (connections, from_field),
        (connections, to_field),
    ):
        ws.column(data, field)
    attributes, _ = ws.attributes(connections, "c")
    return ws.create_vector(
        sql.SQL(
            "WITH points AS (SELECT DISTINCT ON ({id}::text) {id}::text AS id,"
            " ST_GeometryN(a.geom, 1) AS geom FROM {layer} AS a"
            " WHERE a.geom IS NOT NULL ORDER BY {id}::text, a.fid)"
            " SELECT c.fid, ST_MakeLine(s.geom, e.geom) AS geom {attributes}"
            " FROM {table} AS c"
            " LEFT JOIN points AS s ON s.id = {start}::text"
            " LEFT JOIN points AS e ON e.id = {end}::text"
        ).format(
            id=identifier("a", point_id),
            layer=ws.relation(layer),
            attributes=attributes,
            table=ws.relation(connections),
            start=identifier("c", from_field),
            end=identifier("c", to_field),
        ),
        srid=layer.srid,
        name=f"{connections.name or layer.name} lines",
        context=context,
    )
