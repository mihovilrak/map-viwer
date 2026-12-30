"""Geometry checks and repair: line ends that go too far or not far enough."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.library import _relations as r
from mapviewer.library._shapes import in_system, transformed
from mapviewer.library.geometry_checks import (
    LINES,
    PROBLEMS,
    TOLERANCE,
    line_ends,
    line_parts,
    store_problems,
    touching,
)
from mapviewer.library.geometry_repair import with_shapes
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

LONGEST = Param(
    "distance",
    "number",
    minimum=0,
    help="Metres; ends that go farther than this past a crossing are not touched",
)

_EXACT = 1e-6
"""Metres by which calculated lengths may be off."""

_CROSSINGS: LiteralString = """
SELECT p.fid, p.feature_id, p.part, l.line, c.low, c.high, c.low_id, c.high_id,
  s.dangling AS low_loose, e.dangling AS high_loose
FROM {parts} AS p
CROSS JOIN LATERAL (SELECT ST_GeometryN(p.geom, 1) AS line) AS l
CROSS JOIN LATERAL (
  SELECT min(f.at) AS low, max(f.at) AS high,
    (array_agg(f.id ORDER BY round(f.at::numeric, 9), f.id))[1] AS low_id,
    (array_agg(f.id ORDER BY round(f.at::numeric, 9) DESC, f.id))[1] AS high_id
  FROM (
    SELECT o.feature_id AS id, ST_LineLocatePoint(l.line, v.geom) AS at
    FROM {parts} AS o
    CROSS JOIN LATERAL (
      SELECT x.geom FROM ST_DumpPoints(ST_Intersection(l.line, o.geom)) AS x
      UNION ALL SELECT x.geom FROM ST_DumpPoints(ST_Boundary(o.geom)) AS x
      WHERE ST_DWithin(x.geom, l.line, {tolerance})
    ) AS v
    WHERE o.fid <> p.fid AND ST_DWithin(o.geom, p.geom, {tolerance})
  ) AS f
) AS c
CROSS JOIN LATERAL (
  SELECT NOT EXISTS (SELECT 1 FROM {parts} AS o WHERE o.fid <> p.fid
    AND ST_DWithin(o.geom, ST_StartPoint(l.line), {tolerance})) AS dangling
) AS s
CROSS JOIN LATERAL (
  SELECT NOT EXISTS (SELECT 1 FROM {parts} AS o WHERE o.fid <> p.fid
    AND ST_DWithin(o.geom, ST_EndPoint(l.line), {tolerance})) AS dangling
) AS e
WHERE c.low IS NOT NULL AND NOT p.closed
"""
"""For each line that others cross: the first and the last crossing (as a share of its
length), the features there, and whether the ends of the line touch nothing."""


def _parts(ws: Workspace, context: RunContext, layer: Vector) -> tuple[Vector, int]:
    """Return the single lines in a system in metres, and that system."""
    parts = line_parts(ws, context, layer)
    if not r.count(ws, parts):
        return parts, layer.srid
    metric = ws.metric_srid(parts)
    return in_system(ws, parts, metric), metric


def _crossings(ws: Workspace, parts: Vector, tolerance: float) -> sql.Composable:
    return sql.SQL(_CROSSINGS).format(
        parts=ws.relation(parts), tolerance=sql.Literal(tolerance)
    )


@tools.tool(
    "check_overshoots",
    "Check overshoots",
    inputs=[LINES],
    outputs=[PROBLEMS],
    params=[LONGEST, TOLERANCE],
)
def check_overshoots(
    context: RunContext, layer: Vector, distance: float, tolerance: float
) -> Vector:
    """Find the ends of lines that go a little past another line.

    This happens when a line should end at another one but was drawn too long. The
    result has a point at the end of the line, the length of the piece past the last
    crossing in metres, and the id of the line that is crossed there. "Trim overshoots"
    cuts these pieces off.
    """
    ws = Workspace.of(context)
    parts, metric = _parts(ws, context, layer)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT c.feature_id, v.which || ' of the line goes past feature '"
            " || v.other AS problem, v.other AS other_id, v.size AS overshoot,"
            " {point} AS geom FROM ({crossings}) AS c CROSS JOIN LATERAL (VALUES"
            " ('Start', c.low_id, c.low * ST_Length(c.line), c.low_loose,"
            " ST_StartPoint(c.line)),"
            " ('End', c.high_id, (1 - c.high) * ST_Length(c.line), c.high_loose,"
            " ST_EndPoint(c.line))) AS v(which, other, size, loose, geom)"
            " WHERE v.loose AND v.size > {tolerance} AND v.size <= {distance}"
            # Without a piece before the crossing, the line only branches off there.
            " AND ST_Length(c.line) - v.size > {tolerance}"
            " ORDER BY c.feature_id, c.part, v.which DESC"
        ).format(
            point=transformed(sql.Identifier("v", "geom"), metric, layer.srid),
            crossings=_crossings(ws, parts, tolerance),
            tolerance=sql.Literal(tolerance),
            distance=sql.Literal(distance + _EXACT),
        ),
        layer.srid,
        f"{layer.name} overshoots",
    )


def _with_parts(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    parts: Vector,
    shapes: sql.Composable,
    name: str,
) -> Vector:
    """Return a layer in which some of the lines are other ones.

    Args:
        ws: Workspace of the run.
        context: Gets messages.
        layer: The layer.
        parts: Its single lines.
        shapes: Query with ``fid`` of a single line and ``geom``, its new shape in the
            system of the layer, or ``NULL`` if it goes away.
        name: Put after the name of the layer.
    """
    # Lines that are not changed keep their exact coordinates.
    own = line_parts(ws, context, layer)
    new = ws.create_vector(
        sql.SQL(
            "SELECT p.feature_id, p.part, n.fid IS NOT NULL AS touched,"
            " CASE WHEN n.fid IS NULL THEN ST_GeometryN(p.geom, 1) ELSE n.geom END"
            " AS geom FROM {} AS p LEFT JOIN ({}) AS n ON n.fid = p.fid"
        ).format(ws.relation(own), shapes),
        srid=layer.srid,
        keep_empty=True,
    )
    [(count,)] = r.fetch(
        ws,
        sql.SQL("SELECT count(*) FROM {} AS n WHERE n.touched").format(
            ws.relation(new)
        ),
    )
    context.log(f"{count} lines changed")
    return with_shapes(
        ws,
        context,
        layer,
        sql.SQL("CASE WHEN n.touched THEN n.geom ELSE a.geom END"),
        name,
        joins=sql.SQL(
            "JOIN (SELECT m.feature_id, bool_or(m.touched) AS touched,"
            " ST_Collect(ST_GeometryN(m.geom, 1) ORDER BY m.part) AS geom"
            " FROM {} AS m GROUP BY m.feature_id) AS n ON n.feature_id = a.fid"
        ).format(ws.relation(new)),
    )


@tools.tool(
    "trim_overshoots",
    "Trim overshoots",
    inputs=[LINES],
    outputs=[r.RESULT],
    params=[LONGEST, TOLERANCE],
)
def trim_overshoots(
    context: RunContext, layer: Vector, distance: float, tolerance: float
) -> Vector:
    """Cut off the ends of lines that go a little past another line.

    A line is cut at the last place where another line crosses it, if what is behind it
    is short and touches nothing. These are the ends that "Check overshoots" finds.
    Lines that would be cut to nothing are not changed. Use "Extend to nearest line" for
    lines that are too short.
    """
    ws = Workspace.of(context)
    parts, metric = _parts(ws, context, layer)
    shapes = sql.SQL(
        "SELECT t.fid, {back} AS geom FROM (SELECT c.fid, ST_LineSubstring(c.line,"
        " v.low, v.high) AS geom FROM ({crossings}) AS c CROSS JOIN LATERAL"
        " (SELECT ST_Length(c.line) AS size) AS s CROSS JOIN LATERAL (SELECT"
        " CASE WHEN c.low_loose AND c.low * s.size <= {distance}"
        " THEN c.low ELSE 0 END AS low,"
        " CASE WHEN c.high_loose AND (1 - c.high) * s.size <= {distance}"
        " THEN c.high ELSE 1 END AS high) AS v"
        " WHERE (v.high - v.low) * s.size > {tolerance}"
        " AND greatest(v.low, 1 - v.high) * s.size > {tolerance}) AS t"
    ).format(
        back=transformed(sql.Identifier("t", "geom"), metric, layer.srid),
        crossings=_crossings(ws, parts, tolerance),
        distance=sql.Literal(distance + _EXACT),
        tolerance=sql.Literal(tolerance),
    )
    return _with_parts(ws, context, layer, parts, shapes, "trimmed")


_REACH: dict[str, LiteralString] = {
    "straight on": """
        SELECT x.geom, ST_Distance(x.geom, {end}) AS gap
        FROM {parts} AS o CROSS JOIN LATERAL (
          SELECT ST_MakeLine({end}, ST_Translate({end},
            {distance} * sin(ST_Azimuth({before}, {end})),
            {distance} * cos(ST_Azimuth({before}, {end})))) AS geom
        ) AS ray CROSS JOIN LATERAL (
          SELECT y.geom FROM ST_DumpPoints(ST_Boundary(o.geom)) AS y
          WHERE ST_DWithin(y.geom, ray.geom, {tolerance})
          UNION ALL SELECT y.geom
          FROM ST_DumpPoints(ST_Intersection(ray.geom, o.geom)) AS y
        ) AS x
        WHERE o.fid <> p.fid AND ST_DWithin(o.geom, ray.geom, {tolerance})""",
    "to the nearest place": """
        SELECT ST_ClosestPoint(o.geom, {end}) AS geom, ST_Distance(o.geom, {end}) AS gap
        FROM {parts} AS o
        WHERE o.fid <> p.fid AND ST_DWithin(o.geom, {end}, {distance})""",
}
"""Places on other lines that an end of a line can be connected to."""


@tools.tool(
    "extend_to_nearest_line",
    "Extend to nearest line",
    inputs=[LINES],
    outputs=[r.RESULT],
    params=[
        Param(
            "distance",
            "number",
            minimum=0,
            help="Metres; longest piece that is added to an end",
        ),
        Param(
            "direction",
            "choice",
            "straight on",
            choices=tuple(_REACH),
            help="Straight on keeps the direction of the last segment; the nearest"
            " place can be at the side",
        ),
        TOLERANCE,
    ],
)
def extend_to_nearest_line(
    context: RunContext,
    layer: Vector,
    distance: float,
    direction: str,
    tolerance: float,
) -> Vector:
    """Lengthen lines that end a little before another line, so that they meet.

    Only ends that touch nothing are lengthened, up to the first other line on the way.
    These are the ends that "Check undershoots" finds. The other line does not get a
    vertex at the new place; "Node lines" adds them. Heights and measures at the new
    places are those of the end.
    """
    ws = Workspace.of(context)
    parts, metric = _parts(ws, context, layer)
    line = sql.SQL("ST_GeometryN(p.geom, 1)")
    flat = sql.SQL("ST_Force2D({})").format(line)

    def reach(end: LiteralString, before: LiteralString) -> sql.Composable:
        """Return the query for the nearest place that an end can be connected to."""
        return sql.SQL(
            "(SELECT q.geom FROM ({}) AS q WHERE q.gap > {} AND q.gap <= {}"
            " AND NOT EXISTS (SELECT 1 FROM {} AS t WHERE t.fid <> p.fid"
            " AND ST_DWithin(t.geom, {}, {})) ORDER BY q.gap LIMIT 1)"
        ).format(
            sql.SQL(_REACH[direction]).format(
                parts=ws.relation(parts),
                end=sql.SQL(end).format(flat),
                before=sql.SQL(before).format(flat),
                distance=sql.Literal(float(distance)),
                tolerance=sql.Literal(tolerance),
            ),
            sql.Literal(tolerance),
            sql.Literal(distance + _EXACT),
            ws.relation(parts),
            sql.SQL(end).format(flat),
            sql.Literal(tolerance),
        )

    shapes = sql.SQL(
        "SELECT t.fid, {back} AS geom FROM (SELECT p.fid, g.geom FROM {parts} AS p"
        " CROSS JOIN LATERAL (SELECT {first} AS first, {last} AS last) AS e"
        " CROSS JOIN LATERAL (SELECT CASE WHEN e.first IS NULL THEN {line}"
        " ELSE ST_AddPoint({line}, ST_SetSRID(ST_Translate(ST_StartPoint({line}),"
        " ST_X(e.first) - ST_X(ST_StartPoint({line})),"
        " ST_Y(e.first) - ST_Y(ST_StartPoint({line}))), {metric}), 0) END AS geom) AS s"
        " CROSS JOIN LATERAL (SELECT CASE WHEN e.last IS NULL THEN s.geom"
        " ELSE ST_AddPoint(s.geom, ST_SetSRID(ST_Translate(ST_EndPoint({line}),"
        " ST_X(e.last) - ST_X(ST_EndPoint({line})),"
        " ST_Y(e.last) - ST_Y(ST_EndPoint({line}))), {metric})) END AS geom) AS g"
        " WHERE NOT p.closed AND ST_Length(p.geom) > 0"
        " AND (e.first IS NOT NULL OR e.last IS NOT NULL)) AS t"
    ).format(
        back=transformed(sql.Identifier("t", "geom"), metric, layer.srid),
        parts=ws.relation(parts),
        first=reach("ST_StartPoint({0})", "ST_PointN({0}, 2)"),
        last=reach("ST_EndPoint({0})", "ST_PointN({0}, -2)"),
        line=line,
        metric=sql.Literal(metric),
    )
    return _with_parts(ws, context, layer, parts, shapes, "extended")


@tools.tool(
    "delete_short_line_ends",
    "Delete short line ends",
    inputs=[LINES],
    outputs=[r.RESULT],
    params=[
        Param(
            "length",
            "number",
            minimum=0,
            help="Metres; shorter lines with a loose end are removed",
        ),
        Param(
            "isolated",
            "boolean",
            False,
            help="Also remove short lines that do not touch any other line",
        ),
        TOLERANCE,
    ],
)
def delete_short_line_ends(
    context: RunContext, layer: Vector, length: float, isolated: bool, tolerance: float
) -> Vector:
    """Remove short lines that branch off from others and end at nothing.

    Such lines are often left over from drawing or from turning a raster into lines.
    What counts is a whole line, from one end to the other: use "Node lines" first if
    the lines are not split where they meet, or "Trim overshoots" for ends that go past
    a crossing. Lines whose loose end only comes from this are not removed; run the tool
    again for them. Each part of a line with several parts is treated by itself.
    """
    ws = Workspace.of(context)
    parts = line_parts(ws, context, layer)
    space = r.Space.of(ws, layer.srid)
    near = space.near(ws, context, parts)
    loose = sql.SQL(
        "SELECT e.fid, count(*) AS ends FROM {} AS e WHERE NOT {} GROUP BY e.fid"
    ).format(line_ends(ws, parts), touching(space, near, ws, tolerance))
    shapes = sql.SQL(
        "SELECT p.fid, NULL::geometry AS geom FROM {} AS p JOIN ({}) AS l"
        " ON l.fid = p.fid WHERE {} < {} AND (l.ends = 1 OR {})"
    ).format(
        ws.relation(parts),
        loose,
        space.length(sql.SQL("p.geom")),
        sql.Literal(length),
        sql.Literal(isolated),
    )
    return _with_parts(ws, context, layer, parts, shapes, "without short ends")
