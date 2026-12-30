"""Vector geometry: positions along lines, measures and tracks.

A line with several parts is measured part after part, in their order; gaps between
them do not count.
"""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._shapes import (
    LINES,
    POINTS,
    RESULT,
    added_fields,
    check_amount,
    check_type,
    direction_at,
    metric_of,
    number,
    numeric_field,
    reshape,
    total,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

_LINE: LiteralString = "ST_GeometryN(l.geom, 1)"


def stored_parts(
    ws: Workspace, lines: Vector, metric: int, route: str | None = None
) -> Vector:
    """Store the parts of all lines, in metres, with an index.

    The columns are ``line`` (id of the feature), ``route`` (value of a field, as
    text), ``part``, ``start`` and ``length`` (metres; ``start`` is the length of the
    parts before) and ``last``, whether it is the last part.
    """
    name: sql.Composable = sql.SQL("a.fid::text")
    if route is not None:
        ws.column(lines, route)
        name = sql.SQL("{}::text").format(identifier("a", route))
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid AS line, {name} AS route, p.part, p.length, p.last,"
            " p.total - p.length AS start, p.geom FROM {lines} AS a"
            " CROSS JOIN LATERAL ("
            "SELECT d.geom, ST_Length(d.geom) AS length,"
            " row_number() OVER (ORDER BY d.path)::integer AS part,"
            " sum(ST_Length(d.geom)) OVER (ORDER BY d.path) AS total,"
            " lead(true, 1, false) OVER (ORDER BY d.path) IS FALSE AS last"
            " FROM ST_Dump({geom}) AS d"
            " WHERE ST_GeometryType(d.geom) = 'ST_LineString'"
            " AND ST_Length(d.geom) > 0) AS p ORDER BY a.fid, p.part"
        ).format(
            name=name,
            lines=ws.relation(lines),
            geom=transformed(sql.Identifier("a", "geom"), lines.srid, metric),
        ),
        srid=metric,
        name=lines.name,
    )


def _check_unique(ws: Workspace, lines: Vector, field: str) -> None:
    """Stop if two lines have the same route name."""
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT {0}::text FROM {1} AS a WHERE {0} IS NOT NULL"
                " GROUP BY {0}::text HAVING count(*) > 1 LIMIT 1"
            ).format(identifier("a", field), ws.relation(lines)),
            {},
        ).fetchone()
    if row is not None:
        raise ToolError(
            f'Several lines have the value "{row[0]}" in the field "{field}"; combine'
            ' them first with "Collect to multipart" or "Merge lines"'
        )


@tools.tool(
    "locate_points_along_lines",
    "Locate points along lines",
    inputs=[
        Port("points", "vector", help="Point layer"),
        Port("lines", "vector", help="Line layer"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "line_field",
            "field",
            None,
            help="Field of the lines that is copied to the points, such as a name",
        ),
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0,
            help="Metres; points farther away from all lines get empty fields",
        ),
    ],
)
def locate_points_along_lines(
    context: RunContext,
    points: Vector,
    lines: Vector,
    line_field: str | None,
    maximum_distance: float | None,
) -> Vector:
    """Find how far along its nearest line each point is.

    New fields: ``line_id``, ``along`` (metres from the start of the line to the place
    nearest to the point) and ``offset`` (metres between the point and the line). The
    points stay where they are.

    Lines with several parts are measured part after part. For points with several
    parts the first one is used.
    """
    check_type(points, "point")
    check_type(lines, "line")
    ws = Workspace.of(context)
    metric = metric_of(context, lines)
    parts = stored_parts(ws, lines, metric)
    attributes, names = ws.attributes(points, "a")
    fields: dict[str, LiteralString] = {
        "line_id": "s.line",
        "along": "s.along",
        "offset": "s.distance",
    }
    copied: sql.Composable = sql.SQL("")
    join: sql.Composable = sql.SQL("")
    if line_field is not None:
        ws.column(lines, line_field)
        join = sql.SQL("LEFT JOIN {} AS r ON r.fid = s.line").format(ws.relation(lines))
        new, _ = ws.attributes(
            lines,
            "r",
            exclude=[c.name for c in ws.columns(lines) if c.name != line_field],
            prefix="line_",
            taken=[*names, *fields],
        )
        copied = new
    limit: sql.Composable = sql.SQL("true")
    if maximum_distance is not None:
        limit = sql.SQL("ST_DWithin(l.geom, q.geom, {})").format(
            number(maximum_distance)
        )
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {attributes} {fields} {copied}"
            " FROM {points} AS a"
            " CROSS JOIN LATERAL (SELECT ST_Force2D(ST_GeometryN("
            "ST_CollectionExtract({geom}, 1), 1)) AS geom) AS q LEFT JOIN LATERAL ("
            "SELECT l.line, ST_Distance(l.geom, q.geom) AS distance,"
            " l.start + l.length * ST_LineLocatePoint({line}, q.geom) AS along"
            " FROM {parts} AS l WHERE {limit}"
            " ORDER BY l.geom <-> q.geom, l.fid LIMIT 1) AS s ON true {join}"
        ).format(
            attributes=attributes,
            fields=added_fields(names, fields, {}),
            copied=copied,
            points=ws.relation(points),
            geom=transformed(sql.Identifier("a", "geom"), points.srid, metric),
            line=sql.SQL(_LINE),
            parts=ws.relation(parts),
            limit=limit,
            join=join,
        ),
        srid=points.srid,
        name=f"{points.name} located",
        context=context,
    )


ROUTES = Port("lines", "vector", help="Line layer")
EVENTS = Port("events", "table", help="Table with one row for each event")
LINE_ID = Param(
    "line_field", "field", help="Field of the lines with their name or number"
)
EVENT_ID = Param(
    "event_line_field",
    "field",
    help="Field of the events that names the line;"
    " compared as text, so 7 and 7.0 are different",
)


def _place_events(
    context: RunContext,
    lines: Vector,
    events: Table,
    line_field: str,
    event_line_field: str,
    query: LiteralString,
    values: dict[str, sql.Composable],
) -> Vector:
    """Run the query of an event tool; ``e`` is the event, ``{parts}`` the lines."""
    check_type(lines, "line")
    ws = Workspace.of(context)
    ws.column(events, event_line_field)
    ws.column(lines, line_field)
    _check_unique(ws, lines, line_field)
    metric = metric_of(context, lines)
    attributes, _ = ws.attributes(events, "e")
    result = ws.create_vector(
        sql.SQL(
            "SELECT e.fid, {back} AS geom {attributes} FROM {events} AS e"
            " CROSS JOIN LATERAL ("
        ).format(
            back=transformed(sql.Identifier("s", "geom"), metric, lines.srid),
            attributes=attributes,
            events=ws.relation(events),
        )
        + sql.SQL(query).format(
            parts=ws.relation(stored_parts(ws, lines, metric, line_field)),
            route=sql.SQL("{}::text").format(identifier("e", event_line_field)),
            line=sql.SQL(_LINE),
            **values,
        )
        + sql.SQL(") AS s"),
        srid=lines.srid,
        name=f"{events.name or lines.name} events",
    )
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT (SELECT count(*) FROM {}) - (SELECT count(*) FROM {})"
            ).format(
                sql.SQL("{} AS e").format(ws.relation(events)), ws.relation(result)
            )
        ).fetchone()
    if row and row[0]:
        context.log(
            f"{row[0]} events were left out: their line was not found, or the"
            " distance is missing or not on the line",
            "warning",
        )
    return result


@tools.tool(
    "events_from_table_to_points",
    "Events from table to points",
    inputs=[ROUTES, EVENTS],
    outputs=[RESULT],
    params=[
        LINE_ID,
        EVENT_ID,
        Param(
            "distance_field",
            "field",
            help="Field of the events: metres from the start of the line",
        ),
        Param(
            "offset_field",
            "field",
            None,
            help="Field of the events: metres beside the line, positive on the left",
        ),
    ],
)
def events_from_table_to_points(
    context: RunContext,
    lines: Vector,
    events: Table,
    line_field: str,
    event_line_field: str,
    distance_field: str,
    offset_field: str | None,
) -> Vector:
    """Place events such as signs or accidents on lines, by line and distance.

    The points have the fields of the table. Every line needs its own name or number.
    Lines with several parts are measured part after part. Events without a line, or
    beyond its end, are left out.
    """
    ws = Workspace.of(context)
    offset: sql.Composable = number(0)
    if offset_field is not None:
        offset = sql.SQL("coalesce({}, 0)").format(
            numeric_field(ws, events, "e", offset_field)
        )
    direction = direction_at(
        sql.SQL(_LINE), sql.SQL("(l.at - l.start)"), sql.SQL("l.length")
    )
    return _place_events(
        context,
        lines,
        events,
        line_field,
        event_line_field,
        "SELECT CASE WHEN l.aside = 0 THEN l.place ELSE"
        " ST_Translate(l.place, -l.aside * cos({direction}),"
        " l.aside * sin({direction})) END AS geom FROM ("
        "SELECT p.geom, p.start, p.length, v.at, v.aside,"
        " ST_LineInterpolatePoint(ST_GeometryN(p.geom, 1),"
        " greatest(0, least(1, (v.at - p.start) / p.length))) AS place"
        " FROM (SELECT {at} AS at, {offset} AS aside) AS v"
        " JOIN {parts} AS p ON p.route = {route}"
        " AND v.at >= p.start - 1e-6 AND v.at <= p.start + p.length + 1e-6"
        " ORDER BY p.part LIMIT 1) AS l",
        {
            "at": numeric_field(ws, events, "e", distance_field),
            "offset": offset,
            "direction": direction,
        },
    )


@tools.tool(
    "events_from_table_to_lines",
    "Events from table to lines",
    inputs=[ROUTES, EVENTS],
    outputs=[RESULT],
    params=[
        LINE_ID,
        EVENT_ID,
        Param(
            "from_field",
            "field",
            help="Field of the events: metres from the start of the line",
        ),
        Param(
            "to_field",
            "field",
            help="Field of the events: metres from the start of the line",
        ),
    ],
)
def events_from_table_to_lines(
    context: RunContext,
    lines: Vector,
    events: Table,
    line_field: str,
    event_line_field: str,
    from_field: str,
    to_field: str,
) -> Vector:
    """Cut out the stretches of lines that a table describes, such as road surfaces.

    The result has the fields of the table and runs in the direction of the line, also
    if the two distances are the other way round. Every line needs its own name or
    number. Stretches that go beyond the end of the line are cut off there.
    """
    ws = Workspace.of(context)
    return _place_events(
        context,
        lines,
        events,
        line_field,
        event_line_field,
        "SELECT ST_CollectionExtract(ST_Collect(ST_LineSubstring({line},"
        " greatest(0, (v.low - l.start) / l.length),"
        " least(1, (v.high - l.start) / l.length)) ORDER BY l.part), 2) AS geom"
        " FROM (SELECT least({first}, {last}) AS low, greatest({first}, {last})"
        " AS high WHERE {first} <> {last}) AS v"
        " JOIN {parts} AS l ON l.route = {route}"
        " AND v.low < l.start + l.length AND v.high > l.start",
        {
            "first": numeric_field(ws, events, "e", from_field),
            "last": numeric_field(ws, events, "e", to_field),
        },
    )


@tools.tool(
    "create_stationing",
    "Create stationing",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("spacing", "number", 100.0, minimum=0.001, help="Metres"),
        Param(
            "start_value",
            "number",
            0.0,
            minimum=0,
            help="Station of the start of each line, in metres",
        ),
        Param("end", "boolean", True, help="Add a point at the end of each line"),
    ],
)
def create_stationing(
    context: RunContext, layer: Vector, spacing: float, start_value: float, end: bool
) -> Vector:
    """Create points at a fixed spacing along lines, with labels such as 1+250.

    The field ``station`` has the distance from the start in metres plus the start
    value, ``label`` the same as kilometres and metres, and ``angle`` the direction of
    the line in degrees clockwise from north, for turning symbols.

    Lines with several parts are measured part after part.
    """
    check_type(layer, "line")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    length = total(ws, layer, metric, "ST_Length({g})")
    check_amount(length / spacing, "points")
    parts = stored_parts(ws, layer, metric)
    attributes, names = ws.attributes(layer, "a")
    station: LiteralString = "round((s.at + {start})::numeric, 3)"
    line = sql.SQL(_LINE)
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {point} AS geom {attributes} {fields}"
            " FROM {layer} AS a JOIN {parts} AS l ON l.line = a.fid"
            " CROSS JOIN LATERAL ("
            "SELECT i.n * {spacing} AS at FROM generate_series("
            "ceil(l.start / {spacing} - 1e-9)::integer,"
            " floor((l.start + l.length) / {spacing} + 1e-9)::integer) AS i(n)"
            " WHERE l.last OR i.n * {spacing} < l.start + l.length - 1e-9 * {spacing}"
            " UNION ALL SELECT l.start + l.length WHERE {end} AND l.last"
            " AND l.start + l.length - {spacing}"
            " * floor((l.start + l.length) / {spacing} + 1e-9) > 0.001"
            ") AS s ORDER BY a.fid, s.at"
        ).format(
            point=transformed(
                sql.SQL(
                    "ST_LineInterpolatePoint({},"
                    " greatest(0, least(1, (s.at - l.start) / l.length)))"
                ).format(line),
                metric,
                layer.srid,
            ),
            attributes=attributes,
            fields=added_fields(
                names,
                {
                    "station": "(s.at + {start})",
                    "label": "(floor({station} / 1000)::bigint::text || '+' ||"
                    " to_char({station} - 1000 * floor({station} / 1000),"
                    " CASE WHEN {station} = floor({station}) THEN 'FM000'"
                    " ELSE 'FM000.099' END))",
                    "angle": "degrees({direction})",
                },
                {
                    "start": start_value,
                    "station": sql.SQL(station).format(start=number(start_value)),
                    "direction": direction_at(
                        line, sql.SQL("(s.at - l.start)"), sql.SQL("l.length")
                    ),
                },
            ),
            layer=ws.relation(layer),
            parts=ws.relation(parts),
            spacing=number(spacing),
            end=sql.Literal(end),
        ),
        srid=layer.srid,
        name=f"{layer.name} stations",
        context=context,
    )


# --- measures stored in the vertices


def _check_measures(context: RunContext, layer: Vector) -> None:
    ws = Workspace.of(context)
    check_type(layer, "line")
    if not total(ws, layer, layer.srid, "ST_HasM({g})::integer"):
        raise ToolError('The lines have no measures; use "Add measures" first')


@tools.tool(
    "add_measures",
    "Add measures",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "start",
            "number",
            0.0,
            minimum=-1e15,
            maximum=1e15,
            help="Measure at the start of each line",
        ),
        Param(
            "end",
            "number",
            None,
            minimum=-1e15,
            maximum=1e15,
            help="Measure at the end; the start plus the length in metres if empty",
        ),
    ],
)
def add_measures(
    context: RunContext, layer: Vector, start: float, end: float | None
) -> Vector:
    """Store a measure (M value) in every vertex, rising evenly along the line.

    Lines with several parts are measured part after part. Measures that are there
    already are replaced.
    """
    last: sql.Composable = number(end or 0)
    if end is None:
        metric = metric_of(context, layer)
        last = sql.SQL("({} + ST_Length({}))").format(
            number(start),
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
        )
    return reshape(
        context,
        layer,
        "measured",
        # Lines without a length would get "not a number".
        "CASE WHEN ST_Length(l.g) > 0 THEN ST_AddMeasure(l.g, {start}, {last})"
        " WHEN ST_Zmflag(l.g) >= 2 THEN ST_Force4D(ST_Force3DZ(l.g), 0, {start})"
        " ELSE ST_Force3DM(ST_Force2D(l.g), {start}) END",
        joins="CROSS JOIN LATERAL (SELECT ST_CollectionExtract({g}, 2) AS g) AS l",
        kinds=["line"],
        start=start,
        last=last,
    )


@tools.tool(
    "locate_by_measure",
    "Locate by measure",
    inputs=[Port("layer", "vector", help="Line layer with measures (M values)")],
    outputs=[RESULT],
    params=[Param("measure", "number", help="In the units of the measures")],
)
def locate_by_measure(context: RunContext, layer: Vector, measure: float) -> Vector:
    """Create points where lines have a certain measure.

    Lines that do not reach the measure are left out.
    """
    _check_measures(context, layer)
    return reshape(
        context,
        layer,
        "points",
        "ST_CollectionExtract(ST_LocateAlong({g}, {measure}), 1)",
        measure=measure,
    )


@tools.tool(
    "segments_by_measure_range",
    "Segments by measure range",
    inputs=[Port("layer", "vector", help="Line layer with measures (M values)")],
    outputs=[RESULT],
    params=[
        Param("lowest", "number", help="In the units of the measures"),
        Param("highest", "number", help="In the units of the measures"),
    ],
)
def segments_by_measure_range(
    context: RunContext, layer: Vector, lowest: float, highest: float
) -> Vector:
    """Cut out the parts of lines between two measures.

    Lines without such a part are left out.
    """
    if highest <= lowest:
        raise ToolError("The highest measure must be greater than the lowest")
    _check_measures(context, layer)
    return reshape(
        context,
        layer,
        "segments",
        "ST_CollectionExtract(ST_LocateBetween({g}, {lowest}, {highest}), 2)",
        lowest=lowest,
        highest=highest,
    )


@tools.tool(
    "build_tracks_from_points",
    "Build tracks from points",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param("time_field", "field", help="Field of the points with date and time"),
        Param(
            "object_field",
            "field",
            None,
            help="Field of the points that names the object: one track for each",
        ),
    ],
)
def build_tracks_from_points(
    context: RunContext, layer: Vector, time_field: str, object_field: str | None
) -> Vector:
    """Connect the recorded positions of moving objects to tracks.

    New fields: ``points``, ``start_time``, ``end_time`` and ``length`` in metres. The
    time is also stored in the vertices as M value, in seconds since 1970. Points
    without a time, and objects with only one point, are left out.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    kind = ws.column(layer, time_field).kind
    if kind not in ("date", "datetime"):
        raise ToolError(f'The field "{time_field}" does not hold dates')
    metric = metric_of(context, layer)
    time = identifier("a", time_field)
    key: sql.Composable = sql.SQL("")
    group: sql.Composable = sql.SQL("")
    names = []
    if object_field is not None:
        ws.column(layer, object_field)
        names.append(object_field)
        column = identifier("a", object_field)
        key = sql.SQL(", {} AS {}").format(column, identifier(object_field))
        group = sql.SQL("GROUP BY {0} ORDER BY {0}").format(column)
    line = sql.SQL(
        "ST_MakeLine(ST_SetSRID(ST_MakePointM(ST_X(d.geom), ST_Y(d.geom),"
        " extract(epoch FROM {time})::double precision), {srid})"
        " ORDER BY {time}, a.fid)"
    ).format(time=time, srid=sql.Literal(layer.srid))
    return ws.create_vector(
        sql.SQL(
            "SELECT CASE WHEN count(*) > 1 THEN {line} END AS geom {key} {fields}"
            " FROM {layer} AS a CROSS JOIN LATERAL ST_Dump(a.geom) AS d"
            " WHERE ST_GeometryType(d.geom) = 'ST_Point' AND {time} IS NOT NULL"
            " {group}"
        ).format(
            line=line,
            key=key,
            fields=added_fields(
                names,
                {
                    "points": "count(*)::integer",
                    "start_time": "min({time})",
                    "end_time": "max({time})",
                    "length": "ST_Length({track})",
                },
                {"time": time, "track": transformed(line, layer.srid, metric)},
            ),
            layer=ws.relation(layer),
            time=time,
            group=group,
        ),
        srid=layer.srid,
        name=f"{layer.name} tracks",
        context=context,
    )
