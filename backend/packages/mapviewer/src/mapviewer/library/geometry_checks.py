"""Geometry checks: find mistakes in layers and show where they are."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.library import _relations as r
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

LAYER = Port("layer", "vector", help="Layer to check")
POLYGONS = Port("layer", "vector", help="Polygons to check")
LINES = Port("layer", "vector", help="Lines to check")
PROBLEMS = Port("result", "vector", help="The problems; empty if there are none")
TOLERANCE = Param(
    "tolerance",
    "number",
    0.001,
    minimum=0,
    help="Metres; lines that are this close count as touching",
)


def store_problems(
    ws: Workspace,
    context: RunContext,
    query: sql.Composable,
    srid: int,
    name: str,
) -> Vector:
    """Store the problems that a query finds, and log how many there are."""
    result = ws.create_vector(query, srid=srid, name=name, context=context)
    _report(ws, context, result)
    return result


def _report(ws: Workspace, context: RunContext, result: Table) -> None:
    query = sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(result))
    found = r.fetch(ws, query)[0][0]
    if found:
        context.log(f"Problems found: {found}", "warning")
    else:
        context.log("No problems found")


# --- all types


@tools.tool("check_validity", "Check validity", inputs=[LAYER], outputs=[PROBLEMS])
def check_validity(context: RunContext, layer: Vector) -> Vector:
    """Find invalid geometries, with the reason and the place.

    The result has a point for each invalid feature. Only its first problem is
    shown, so check again after repairing it. "Fix geometries" repairs most
    problems.
    """
    ws = Workspace.of(context)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, d.reason::text AS problem,"
            " coalesce(ST_SetSRID(d.location, {srid}),"
            " ST_SetSRID(ST_Centroid(ST_Envelope(a.geom)), {srid})) AS geom"
            " FROM {layer} AS a CROSS JOIN LATERAL ST_IsValidDetail(a.geom) AS d"
            " WHERE NOT d.valid"
        ).format(srid=sql.Literal(layer.srid), layer=ws.relation(layer)),
        layer.srid,
        f"{layer.name} invalid",
    )


@tools.tool(
    "check_self_intersections",
    "Check self-intersections",
    inputs=[LAYER],
    outputs=[PROBLEMS],
)
def check_self_intersections(context: RunContext, layer: Vector) -> Vector:
    """Find the places where a line or a polygon ring crosses or touches itself.

    The result has a point for each place. Where a line runs over itself, both
    ends of that stretch are marked. Rings are checked one by one; use "Check
    validity" to find rings that cross each other.
    """
    ws = Workspace.of(context)
    # Merging a line with itself cuts it where it meets itself. A place that has
    # more ends of the pieces than of the original parts is such a cut.
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT s.fid AS feature_id, 'Self-intersection'::text AS problem,"
            " e.geom AS geom FROM"
            " (SELECT a.fid, ST_CollectionExtract(a.geom, 2) AS line FROM {layer} AS a"
            " UNION ALL SELECT a.fid, q.geom FROM {layer} AS a CROSS JOIN LATERAL"
            " ST_Dump(ST_Boundary(ST_CollectionExtract(a.geom, 3))) AS q) AS s"
            " CROSS JOIN LATERAL (SELECT c.geom FROM"
            " (SELECT unnest(ARRAY[ST_StartPoint(p.geom), ST_EndPoint(p.geom)])"
            " AS geom, 1 AS n FROM ST_Dump(ST_UnaryUnion(s.line)) AS p"
            " UNION ALL"
            " SELECT unnest(ARRAY[ST_StartPoint(p.geom), ST_EndPoint(p.geom)]), -1"
            " FROM ST_Dump(s.line) AS p) AS c"
            " GROUP BY c.geom HAVING sum(c.n) > 0) AS e"
            " WHERE NOT ST_IsSimple(s.line)"
        ).format(layer=ws.relation(layer)),
        layer.srid,
        f"{layer.name} self-intersections",
    )


@tools.tool(
    "check_duplicate_geometries",
    "Check duplicate geometries",
    inputs=[LAYER],
    outputs=[PROBLEMS],
)
def check_duplicate_geometries(context: RunContext, layer: Vector) -> Vector:
    """Find features with the same shape as a feature with a lower id.

    The direction and the order of the vertices do not matter. "Delete duplicate
    geometries" removes what is found here.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    attributes, names = ws.attributes(layer, "a")
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid, a.geom {} {} FROM {} AS a CROSS JOIN LATERAL"
            " (SELECT min(o.fid) AS fid FROM {} AS o"
            " WHERE o.fid < a.fid AND ST_Equals(o.geom, a.geom)) AS m"
            " WHERE m.fid IS NOT NULL"
        ).format(
            r.new_columns(
                {
                    "feature_id": sql.SQL("a.fid"),
                    "problem": sql.SQL("'Same shape as feature ' || m.fid"),
                    "duplicate_of": sql.SQL("m.fid"),
                },
                names,
            ),
            attributes,
            ws.relation(layer),
            ws.relation(layer),
        ),
        layer.srid,
        f"{layer.name} duplicates",
    )


@tools.tool(
    "check_duplicate_vertices",
    "Check duplicate vertices",
    inputs=[LAYER],
    outputs=[PROBLEMS],
)
def check_duplicate_vertices(context: RunContext, layer: Vector) -> Vector:
    """Find vertices of lines and polygons that repeat the one before.

    Only vertices at exactly the same place are found.
    """
    ws = Workspace.of(context)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT s.fid AS feature_id, 'Repeated vertex'::text AS problem, s.geom"
            " FROM (SELECT a.fid, p.geom, lag(p.geom) OVER"
            " (PARTITION BY a.fid, p.path[1:cardinality(p.path) - 1]"
            " ORDER BY p.path[cardinality(p.path)]) AS previous"
            " FROM {} AS a CROSS JOIN LATERAL ST_DumpPoints(a.geom) AS p"
            " WHERE ST_Dimension(a.geom) > 0) AS s WHERE s.geom = s.previous"
        ).format(ws.relation(layer)),
        layer.srid,
        f"{layer.name} repeated vertices",
    )


@tools.tool(
    "check_empty_geometries",
    "Check empty geometries",
    inputs=[LAYER],
    outputs=[Port("result", "table", help="The features; empty if there are none")],
)
def check_empty_geometries(context: RunContext, layer: Vector) -> Table:
    """Find features that have attributes but no geometry.

    The result is a table, because there is nothing to show on the map.
    """
    ws = Workspace.of(context)
    attributes, names = ws.attributes(layer, "a")
    result = ws.create_table(
        sql.SQL(
            "SELECT a.fid {} {} FROM {} AS a WHERE a.geom IS NULL OR ST_IsEmpty(a.geom)"
        ).format(
            r.new_columns(
                {
                    "feature_id": sql.SQL("a.fid"),
                    "problem": sql.SQL("'No geometry'::text"),
                },
                names,
            ),
            attributes,
            ws.relation(layer),
        ),
        name=f"{layer.name} without geometry",
    )
    _report(ws, context, result)
    return result


@tools.tool(
    "check_features_not_inside",
    "Check features not inside",
    inputs=[
        LAYER,
        Port("boundary", "vector", help="Polygons that should cover the layer"),
    ],
    outputs=[PROBLEMS],
)
def check_features_not_inside(
    context: RunContext, layer: Vector, boundary: Vector
) -> Vector:
    """Find features that are not completely inside the polygons of a layer.

    The result has the parts that are outside. A feature may lie across several
    polygons, if there is no gap between them.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    boundary = r.aligned(
        ws,
        context,
        boundary,
        layer.srid,
        valid=True,
        only=r.POLYGONS,
        what="boundary",
    )
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, CASE WHEN u.geom IS NULL"
            " THEN 'Completely outside' ELSE 'Partly outside' END AS problem, g.geom"
            " FROM {} AS a CROSS JOIN LATERAL (SELECT ST_Union(m.geom) AS geom"
            " FROM {} AS m WHERE ST_Intersects(m.geom, a.geom)) AS u"
            " CROSS JOIN LATERAL (SELECT CASE WHEN u.geom IS NULL THEN a.geom"
            " ELSE ST_CollectionExtract(ST_Difference(a.geom, u.geom),"
            " ST_Dimension(a.geom) + 1) END AS geom OFFSET 0) AS g"
            " WHERE NOT ST_IsEmpty(g.geom)"
        ).format(ws.relation(layer), ws.relation(boundary)),
        layer.srid,
        f"{layer.name} outside",
    )


# --- points


def _uncovered_points(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    other: Vector,
    test: sql.Composable,
    problem: str,
    name: str,
) -> Vector:
    """Find the points ``d.geom`` of a layer without a match ``o``."""
    r.require(layer, r.POINTS, what="layer")
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, {}::text AS problem, d.geom FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump(a.geom) AS d"
            " WHERE NOT EXISTS (SELECT 1 FROM {} AS o WHERE {})"
        ).format(sql.Literal(problem), ws.relation(layer), ws.relation(other), test),
        layer.srid,
        f"{layer.name} {name}",
    )


@tools.tool(
    "check_points_outside_polygons",
    "Check points outside polygons",
    inputs=[
        Port("layer", "vector", help="Points to check"),
        Port("polygons", "vector", help="Polygons that should contain them"),
    ],
    outputs=[PROBLEMS],
)
def check_points_outside_polygons(
    context: RunContext, layer: Vector, polygons: Vector
) -> Vector:
    """Find points that are not in any polygon.

    Points exactly on a border count as inside.
    """
    ws = Workspace.of(context)
    polygons = r.aligned(
        ws,
        context,
        polygons,
        layer.srid,
        valid=True,
        only=r.POLYGONS,
        what="polygons",
    )
    test = sql.SQL("ST_Intersects(o.geom, d.geom)")
    return _uncovered_points(
        ws, context, layer, polygons, test, "Not in a polygon", "outside polygons"
    )


@tools.tool(
    "check_points_outside_lines",
    "Check points outside lines",
    inputs=[
        Port("layer", "vector", help="Points to check"),
        Port("lines", "vector", help="Lines that they should be on"),
    ],
    outputs=[PROBLEMS],
    params=[TOLERANCE],
)
def check_points_outside_lines(
    context: RunContext, layer: Vector, lines: Vector, tolerance: float
) -> Vector:
    """Find points that are not on any line.

    "Snap points to lines" moves them there.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    near = space.near(ws, context, lines, only=r.LINES, what="lines")
    test = sql.SQL("ST_DWithin({}, {}, {})").format(
        space.other(sql.SQL("o.geom")),
        space.shape(sql.SQL("d.geom")),
        sql.Literal(tolerance),
    )
    return _uncovered_points(
        ws, context, layer, near, test, "Not on a line", "not on lines"
    )


# --- lines


def line_parts(ws: Workspace, context: RunContext, layer: Vector) -> Vector:
    """Return the single lines of a layer as a layer of their own.

    Its field ``feature_id`` is the id of the feature, and ``closed`` tells
    whether a line ends where it starts.
    """
    r.require(layer, r.LINES, what="layer")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid AS feature_id, d.path[1] AS part,"
            " ST_IsClosed(d.geom) AS closed, d.geom FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump(ST_CollectionExtract(a.geom, 2)) AS d"
        ).format(ws.relation(layer)),
        srid=layer.srid,
        name=layer.name,
    )


def line_ends(ws: Workspace, parts: Vector) -> sql.Composable:
    """Return a query for both ends of each open line, from :func:`line_parts`."""
    line = sql.SQL("ST_GeometryN(p.geom, 1)")
    return sql.SQL(
        "(SELECT p.fid, p.feature_id, e.which, e.geom FROM {} AS p"
        " CROSS JOIN LATERAL (VALUES ('Start', ST_StartPoint({})),"
        " ('End', ST_EndPoint({}))) AS e(which, geom) WHERE NOT p.closed)"
    ).format(ws.relation(parts), line, line)


def touching(
    space: r.Space, near: Vector, ws: Workspace, distance: float
) -> sql.Composable:
    """Return a condition: another line is within a distance of the end ``e``."""
    return sql.SQL(
        "EXISTS (SELECT 1 FROM {} AS o WHERE o.fid <> e.fid AND ST_DWithin({}, {}, {}))"
    ).format(
        ws.relation(near),
        space.other(sql.SQL("o.geom")),
        space.shape(sql.SQL("e.geom")),
        sql.Literal(distance),
    )


@tools.tool(
    "check_dangling_line_ends",
    "Check dangling line ends",
    inputs=[LINES],
    outputs=[PROBLEMS],
    params=[TOLERANCE],
)
def check_dangling_line_ends(
    context: RunContext, layer: Vector, tolerance: float
) -> Vector:
    """Find the ends of lines that do not touch any other line.

    In a network, only dead ends should be found. An end that touches the
    middle of another line counts as connected; an end that touches its own
    line does not.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    parts = line_parts(ws, context, layer)
    near = space.near(ws, context, parts)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT e.feature_id, e.which || ' of the line touches nothing' AS problem,"
            " e.geom FROM {} AS e WHERE NOT {}"
        ).format(line_ends(ws, parts), touching(space, near, ws, tolerance)),
        layer.srid,
        f"{layer.name} dangling ends",
    )


@tools.tool(
    "check_undershoots",
    "Check undershoots",
    inputs=[LINES],
    outputs=[PROBLEMS],
    params=[
        Param(
            "distance",
            "number",
            minimum=0,
            help="Metres; largest gap between the end and another line",
        ),
        TOLERANCE,
    ],
)
def check_undershoots(
    context: RunContext, layer: Vector, distance: float, tolerance: float
) -> Vector:
    """Find the ends of lines that nearly touch another line.

    The result has the gap in metres and the id of the nearest other line.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    parts = line_parts(ws, context, layer)
    near = space.near(ws, context, parts)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT e.feature_id, e.which || ' of the line nearly touches feature '"
            " || o.feature_id AS problem, o.feature_id AS near_id,"
            " o._near_distance AS gap, e.geom FROM {ends} AS e"
            " CROSS JOIN LATERAL {nearest} AS o WHERE NOT {touching}"
        ).format(
            ends=line_ends(ws, parts),
            nearest=space.nearest(
                ws,
                near,
                sql.SQL("e.geom"),
                maximum=distance,
                exclude=sql.SQL("o.fid = e.fid"),
            ),
            touching=touching(space, near, ws, tolerance),
        ),
        layer.srid,
        f"{layer.name} undershoots",
    )


@tools.tool(
    "check_pseudo_nodes", "Check pseudo nodes", inputs=[LINES], outputs=[PROBLEMS]
)
def check_pseudo_nodes(context: RunContext, layer: Vector) -> Vector:
    """Find places where exactly two lines meet end to end.

    Such lines could be one line, unless their attributes differ. Only ends at
    exactly the same place are found. "Dissolve pseudo nodes" joins the lines.
    """
    ws = Workspace.of(context)
    parts = line_parts(ws, context, layer)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT s.feature_id, 'Joins only features ' || s.feature_id || ' and '"
            " || s.other_id AS problem, s.other_id, s.geom FROM"
            " (SELECT e.geom, min(e.feature_id) AS feature_id,"
            " max(e.feature_id) AS other_id FROM {} AS e GROUP BY e.geom"
            " HAVING count(*) = 2 AND count(DISTINCT e.fid) = 2) AS s"
            " WHERE (SELECT count(*) FROM {} AS o WHERE ST_Intersects(o.geom, s.geom))"
            " = 2"
        ).format(line_ends(ws, parts), ws.relation(parts)),
        layer.srid,
        f"{layer.name} pseudo nodes",
    )


@tools.tool(
    "check_line_crossings_without_node",
    "Check line crossings without node",
    inputs=[LINES],
    outputs=[PROBLEMS],
)
def check_line_crossings_without_node(context: RunContext, layer: Vector) -> Vector:
    """Find places where two lines cross but do not both have a vertex.

    In a network, such lines are not connected. Bridges and tunnels are found
    as well.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, only=r.LINES)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, 'Crosses feature ' || o.fid"
            " || ' without a shared vertex' AS problem, o.fid AS other_id, d.geom"
            " FROM {} AS a JOIN {} AS o ON a.fid < o.fid"
            " AND ST_Intersects(a.geom, o.geom) CROSS JOIN LATERAL"
            " ST_Dump(ST_CollectionExtract(ST_Intersection(a.geom, o.geom), 1)) AS d"
            " WHERE NOT (ST_Intersects(ST_Points(a.geom), d.geom)"
            " AND ST_Intersects(ST_Points(o.geom), d.geom))"
        ).format(ws.relation(layer), ws.relation(layer)),
        layer.srid,
        f"{layer.name} crossings",
    )


@tools.tool(
    "check_small_segments",
    "Check small segments",
    inputs=[LAYER],
    outputs=[PROBLEMS],
    params=[Param("minimum_length", "number", minimum=0, help="Metres")],
)
def check_small_segments(
    context: RunContext, layer: Vector, minimum_length: float
) -> Vector:
    """Find straight pieces between two vertices that are shorter than a length."""
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, 'Short segment'::text AS problem,"
            " m.length, d.geom FROM {} AS a"
            " CROSS JOIN LATERAL ST_DumpSegments(a.geom) AS d"
            " CROSS JOIN LATERAL (SELECT {} AS length OFFSET 0) AS m"
            " WHERE m.length < {}"
        ).format(
            ws.relation(layer),
            space.length(sql.SQL("d.geom")),
            sql.Literal(minimum_length),
        ),
        layer.srid,
        f"{layer.name} short segments",
    )


# --- polygons


@tools.tool(
    "check_overlaps",
    "Check overlaps",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[
        Param(
            "minimum_area",
            "number",
            0,
            minimum=0,
            help="Square metres; smaller overlaps are ignored",
        )
    ],
)
def check_overlaps(context: RunContext, layer: Vector, minimum_area: float) -> Vector:
    """Find areas that are covered by more than one polygon of the layer.

    The result has the shared area of each pair of polygons, in square metres.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, 'Overlaps feature ' || o.fid AS problem,"
            " o.fid AS other_id, m.area, g.geom FROM {layer} AS a"
            " JOIN {layer} AS o ON a.fid < o.fid AND ST_Intersects(a.geom, o.geom)"
            " CROSS JOIN LATERAL (SELECT ST_CollectionExtract("
            "ST_Intersection(a.geom, o.geom), 3) AS geom OFFSET 0) AS g"
            " CROSS JOIN LATERAL (SELECT {area} AS area OFFSET 0) AS m"
            " WHERE m.area > 0 AND m.area >= {minimum}"
        ).format(
            layer=ws.relation(layer),
            area=space.area(sql.SQL("g.geom")),
            minimum=sql.Literal(minimum_area),
        ),
        layer.srid,
        f"{layer.name} overlaps",
    )


def gaps(
    ws: Workspace, layer: Vector, space: r.Space, maximum_area: float | None
) -> sql.Composable:
    """Return a query for the areas enclosed by several polygons of a layer.

    The columns are ``geom``, ``area`` and ``ids``, an array.

    Args:
        ws: Workspace of the run.
        layer: Valid polygons.
        space: How to measure.
        maximum_area: Largest gap in square metres.
    """
    limit = sql.SQL("true")
    if maximum_area is not None:
        limit = sql.SQL("m.area <= {}").format(sql.Literal(maximum_area))
    # Every ring inside the merged layer encloses a gap. Polygons that lie in it
    # without touching the ring are cut out.
    return sql.SQL(
        "SELECT g.geom, m.area, n.ids FROM"
        " (SELECT (ST_DumpRings(p.geom)).* FROM"
        " (SELECT (ST_Dump(ST_Union(a.geom))).geom FROM {layer} AS a) AS p) AS h"
        " CROSS JOIN LATERAL (SELECT array_agg(o.fid ORDER BY o.fid) AS ids"
        " FROM {layer} AS o WHERE ST_Intersects(o.geom, ST_ExteriorRing(h.geom))) AS n"
        " CROSS JOIN LATERAL (SELECT ST_Union(o.geom) AS geom FROM {layer} AS o"
        " WHERE ST_Intersects(o.geom, h.geom)"
        " AND ST_Relate(o.geom, h.geom, 'T********')) AS i"
        " CROSS JOIN LATERAL (SELECT CASE WHEN i.geom IS NULL THEN h.geom ELSE"
        " ST_CollectionExtract(ST_Difference(h.geom, i.geom), 3) END AS geom"
        " OFFSET 0) AS g"
        " CROSS JOIN LATERAL (SELECT {area} AS area OFFSET 0) AS m"
        " WHERE h.path[1] > 0 AND cardinality(n.ids) > 1 AND {limit}"
    ).format(layer=ws.relation(layer), area=space.area(sql.SQL("g.geom")), limit=limit)


@tools.tool(
    "check_gaps",
    "Check gaps",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[
        Param(
            "maximum_area",
            "number",
            None,
            minimum=0,
            help="Square metres; larger gaps are ignored. All gaps if empty",
        )
    ],
)
def check_gaps(
    context: RunContext, layer: Vector, maximum_area: float | None
) -> Vector:
    """Find empty areas that are enclosed by several polygons of the layer.

    Holes in a single polygon are not reported, nor are gaps that are open to
    the outside. "feature_ids" lists the polygons around the gap.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT s.ids[1] AS feature_id, 'Gap between polygons'::text AS problem,"
            " array_to_string(s.ids, ', ') AS feature_ids, s.area, s.geom"
            " FROM ({}) AS s"
        ).format(gaps(ws, layer, space, maximum_area)),
        layer.srid,
        f"{layer.name} gaps",
    )


def _parts(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    values: dict[LiteralString, sql.Composable],
    problem: str,
    condition: sql.Composable,
    name: str,
) -> Vector:
    """Find parts ``d.geom`` of polygons by values calculated for them, ``m``."""
    r.require(layer, r.POLYGONS, what="layer")
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, {}::text AS problem, m.*, d.geom"
            " FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump(ST_CollectionExtract(a.geom, 3)) AS d"
            " CROSS JOIN LATERAL (SELECT {} OFFSET 0) AS m WHERE {}"
        ).format(
            sql.Literal(problem),
            ws.relation(layer),
            sql.SQL(", ").join(
                sql.SQL("{} AS {}").format(value, sql.Identifier(key))
                for key, value in values.items()
            ),
            condition,
        ),
        layer.srid,
        f"{layer.name} {name}",
    )


@tools.tool(
    "check_small_polygons",
    "Check small polygons",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[Param("minimum_area", "number", minimum=0, help="Square metres")],
)
def check_small_polygons(
    context: RunContext, layer: Vector, minimum_area: float
) -> Vector:
    """Find polygons that are smaller than an area.

    Each part of a feature is checked by itself.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    return _parts(
        ws,
        context,
        layer,
        {"area": space.area(sql.SQL("d.geom"))},
        "Small polygon",
        sql.SQL("m.area < {}").format(sql.Literal(minimum_area)),
        "small polygons",
    )


@tools.tool(
    "check_sliver_polygons",
    "Check sliver polygons",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[
        Param(
            "compactness",
            "number",
            0.1,
            minimum=0,
            maximum=1,
            help="Polygons below it are reported; 1 is a circle, 0.79 a square",
        ),
        Param(
            "maximum_area",
            "number",
            None,
            minimum=0,
            help="Square metres; larger polygons are ignored. No limit if empty",
        ),
    ],
)
def check_sliver_polygons(
    context: RunContext, layer: Vector, compactness: float, maximum_area: float | None
) -> Vector:
    """Find long, thin polygons, which are often left over from overlays.

    The compactness is 4 pi times the area, divided by the square of the
    perimeter. Large polygons with a very detailed border also have a low value,
    so set a maximum area for them. Each part of a feature is checked by itself.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    shape = sql.SQL("d.geom")
    condition = sql.SQL("m.compactness < {}").format(sql.Literal(compactness))
    if maximum_area is not None:
        condition = sql.SQL("{} AND m.area <= {}").format(
            condition, sql.Literal(maximum_area)
        )
    area = space.area(shape)
    return _parts(
        ws,
        context,
        layer,
        {
            "area": area,
            "compactness": sql.SQL(
                "least(4 * pi() * {} / nullif({} ^ 2, 0), 1)"
            ).format(area, space.perimeter(shape)),
        },
        "Long, thin polygon",
        condition,
        "slivers",
    )


@tools.tool(
    "check_holes",
    "Check holes",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[
        Param(
            "maximum_area",
            "number",
            None,
            minimum=0,
            help="Square metres; larger holes are ignored. All holes if empty",
        )
    ],
)
def check_holes(
    context: RunContext, layer: Vector, maximum_area: float | None
) -> Vector:
    """Find the holes in polygons.

    The result has the shape of each hole and its area in square metres.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POLYGONS, what="layer")
    space = r.Space.of(ws, layer.srid)
    limit = sql.SQL("true")
    if maximum_area is not None:
        limit = sql.SQL("m.area <= {}").format(sql.Literal(maximum_area))
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, 'Hole'::text AS problem, m.area, h.geom"
            " FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump(ST_CollectionExtract(a.geom, 3)) AS d"
            " CROSS JOIN LATERAL ST_DumpRings(d.geom) AS h"
            " CROSS JOIN LATERAL (SELECT {} AS area OFFSET 0) AS m"
            " WHERE h.path[1] > 0 AND {}"
        ).format(ws.relation(layer), space.area(sql.SQL("h.geom")), limit),
        layer.srid,
        f"{layer.name} holes",
    )


@tools.tool(
    "check_polygon_coverage",
    "Check polygon coverage",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[
        Param(
            "gap_width",
            "number",
            0,
            minimum=0,
            help="Metres; also report gaps up to this width. 0 finds only overlaps"
            " and borders that do not match",
        )
    ],
)
def check_polygon_coverage(
    context: RunContext, layer: Vector, gap_width: float
) -> Vector:
    """Find the borders of polygons that do not match those of their neighbours.

    Borders match if both polygons have the same vertices there, and do not
    overlap. The other coverage tools need this. "Clean coverage" repairs most
    problems.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    # An empty layer has no middle to measure in, and nothing to measure.
    metric = ws.metric_srid(layer) if r.count(ws, layer) else layer.srid
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT s.fid AS feature_id,"
            " 'Border does not match a neighbour'::text AS problem,"
            " ST_Transform(ST_SetSRID(s.edges, {}), {}) AS geom FROM (SELECT a.fid,"
            " ST_CoverageInvalidEdges(ST_Force2D(ST_Transform(a.geom, {})), {})"
            " OVER () AS edges"
            " FROM {} AS a) AS s WHERE s.edges IS NOT NULL"
        ).format(
            sql.Literal(metric),  # the coverage functions drop it
            sql.Literal(layer.srid),
            sql.Literal(metric),
            sql.Literal(gap_width),
            ws.relation(layer),
        ),
        layer.srid,
        f"{layer.name} coverage problems",
    )
