"""Geometry repair: correct mistakes in layers, and work on coverages."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.library.geometry_checks import gaps, line_parts
from mapviewer.library.overlay import remove_covered
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

LAYER = Port("layer", "vector", help="Layer to repair")
POLYGONS = Port("layer", "vector", help="Polygons")
LINES = Port("layer", "vector", help="Lines")


def with_shapes(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    shape: sql.Composable,
    name: str,
    *,
    joins: sql.Composable | None = None,
    where: sql.Composable | None = None,
) -> Vector:
    """Store a layer with new geometries, and all its ids and attributes.

    Args:
        ws: Workspace of the run.
        context: Gets messages.
        layer: Layer with the alias ``a``.
        shape: New geometry.
        name: Added to the name of the layer.
        joins: SQL that follows the table in the ``FROM`` clause.
        where: Only these rows are kept.
    """
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, {} AS geom {} FROM {} AS a {} WHERE {}").format(
            shape,
            attributes,
            ws.relation(layer),
            joins or sql.SQL(""),
            where or sql.SQL("true"),
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


def _count(ws: Workspace, layer: Vector, condition: LiteralString) -> int:
    query = sql.SQL("SELECT count(*) FROM {} AS a WHERE {}")
    return r.fetch(ws, query.format(ws.relation(layer), sql.SQL(condition)))[0][0]


# --- shapes


@tools.tool(
    "fix_geometries",
    "Fix geometries",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param(
            "method",
            "choice",
            "linework",
            choices=("linework", "structure"),
            help="Linework keeps all borders, and areas covered twice become holes;"
            " structure merges outer rings and cuts out the inner ones",
        )
    ],
)
def fix_geometries(context: RunContext, layer: Vector, method: str) -> Vector:
    """Repair invalid geometries, such as polygons that cross themselves.

    Valid features are not changed. A repaired feature can have more parts than
    before. What is left of a polygon without any area is a line, so such a
    feature is left out. Look at the results: only you know what was meant.
    """
    ws = Workspace.of(context)
    broken = _count(ws, layer, "NOT ST_IsValid(a.geom)")
    context.log(f"{broken} invalid geometries")
    options = sql.SQL(
        "'method=linework'"
        if method == "linework"
        else "'method=structure keepcollapsed=false'"
    )
    return with_shapes(
        ws,
        context,
        layer,
        sql.SQL(
            "CASE WHEN ST_IsValid(a.geom) THEN a.geom ELSE ST_CollectionExtract("
            "ST_MakeValid(a.geom, {}), ST_Dimension(a.geom) + 1) END"
        ).format(options),
        "fixed",
    )


@tools.tool(
    "make_lines_simple", "Make lines simple", inputs=[LINES], outputs=[r.RESULT]
)
def make_lines_simple(context: RunContext, layer: Vector) -> Vector:
    """Split lines where they cross themselves.

    Such a line becomes a feature with several parts that meet at the crossing. A
    loop becomes two parts.
    Stretches that a line runs along twice are kept once. Other lines are not
    changed.
    """
    ws = Workspace.of(context)
    r.require(layer, r.LINES, what="layer")
    crossing = _count(ws, layer, "NOT ST_IsSimple(a.geom)")
    context.log(f"{crossing} lines cross themselves")
    return with_shapes(
        ws,
        context,
        layer,
        sql.SQL(
            # A closed loop has no ends, so other parts would touch it in its
            # middle, which is not simple: cut it in two halves.
            "CASE WHEN ST_IsSimple(a.geom) THEN a.geom ELSE (SELECT ST_Collect(p.geom)"
            " FROM ST_Dump(ST_UnaryUnion(a.geom)) AS d CROSS JOIN LATERAL"
            " (SELECT d.geom WHERE NOT ST_IsClosed(d.geom) UNION ALL"
            " SELECT ST_LineSubstring(d.geom, h.start, h.start + 0.5)"
            " FROM (VALUES (0.0::float8), (0.5::float8)) AS h(start)"
            " WHERE ST_IsClosed(d.geom)) AS p) END"
        ),
        "simple",
    )


@tools.tool(
    "force_right_hand_rule",
    "Force right-hand rule",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
)
def force_right_hand_rule(context: RunContext, layer: Vector) -> Vector:
    """Give the rings of all polygons the same direction.

    Outer rings run clockwise and holes the other way, so the area is always on
    the right, as in shapefiles. The shapes do not change.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POLYGONS, what="layer")
    return with_shapes(ws, context, layer, sql.SQL("ST_ForceRHR(a.geom)"), "oriented")


# --- features


@tools.tool(
    "delete_duplicate_geometries",
    "Delete duplicate geometries",
    inputs=[LAYER],
    outputs=[r.RESULT],
)
def delete_duplicate_geometries(context: RunContext, layer: Vector) -> Vector:
    """Keep only one of the features that have the same shape.

    The feature with the lowest id stays. The attributes of the others are
    lost, also if they are different: look at them with "Check duplicate
    geometries" first.
    """
    ws = Workspace.of(context)
    checked = r.aligned(ws, context, layer, layer.srid, valid=True)
    result = with_shapes(
        ws,
        context,
        layer,
        sql.SQL("a.geom"),
        "without duplicates",
        where=sql.SQL(
            "a.fid NOT IN (SELECT n.fid FROM {checked} AS n JOIN {checked} AS o"
            " ON o.fid < n.fid AND ST_Equals(o.geom, n.geom))"
        ).format(checked=ws.relation(checked)),
    )
    removed = _count(ws, layer, "NOT ST_IsEmpty(a.geom)") - r.count(ws, result)
    context.log(f"{removed} duplicates removed")
    return result


@tools.tool(
    "delete_overlaps",
    "Delete overlaps",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[
        Param(
            "keep",
            "choice",
            "lowest id",
            choices=("lowest id", "largest", "smallest"),
            help="Which polygon keeps the shared area",
        )
    ],
)
def delete_overlaps(context: RunContext, layer: Vector, keep: str) -> Vector:
    """Cut the area that polygons share out of all but one of them.

    Polygons that are covered completely by others are left out.
    """
    ws = Workspace.of(context)
    wins: dict[str, LiteralString] = {
        "lowest id": "m.fid < a.fid",
        "largest": "(ST_Area(m.geom), a.fid) > (ST_Area(a.geom), m.fid)",
        "smallest": "(ST_Area(m.geom), m.fid) < (ST_Area(a.geom), a.fid)",
    }
    name = f"{layer.name} without overlaps"
    return remove_covered(ws, context, layer, sql.SQL(wins[keep]), name)


@tools.tool(
    "fill_gaps",
    "Fill gaps",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[
        Param(
            "maximum_area",
            "number",
            None,
            minimum=0,
            help="Square metres; larger gaps stay. All gaps are filled if empty",
        )
    ],
)
def fill_gaps(context: RunContext, layer: Vector, maximum_area: float | None) -> Vector:
    """Add the gaps between polygons to the neighbour with the longest border.

    A gap is an empty area enclosed by several polygons, as in "Check gaps".
    Holes in a single polygon are not filled.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    # The planar length is enough to compare neighbours of one gap.
    found = ws.create_vector(
        sql.SQL(
            "SELECT s.geom, n.fid AS neighbour FROM ({}) AS s CROSS JOIN LATERAL"
            " (SELECT o.fid FROM {} AS o WHERE o.fid = ANY(s.ids) ORDER BY ST_Length("
            "ST_CollectionExtract(ST_Intersection(ST_Boundary(o.geom),"
            " ST_Boundary(s.geom)), 2)) DESC, o.fid LIMIT 1) AS n"
        ).format(gaps(ws, layer, space, maximum_area), ws.relation(layer)),
        srid=layer.srid,
    )
    context.log(f"{r.count(ws, found)} gaps filled")
    return with_shapes(
        ws,
        context,
        layer,
        sql.SQL("coalesce(ST_Union(a.geom, u.geom), a.geom)"),
        "filled",
        joins=sql.SQL(
            "LEFT JOIN (SELECT g.neighbour, ST_Union(g.geom) AS geom FROM {} AS g"
            " GROUP BY g.neighbour) AS u ON u.neighbour = a.fid"
        ).format(ws.relation(found)),
    )


# --- lines


@tools.tool(
    "snap_line_ends_together",
    "Snap line ends together",
    inputs=[LINES],
    outputs=[r.RESULT],
    params=[
        Param(
            "distance",
            "number",
            minimum=0,
            help="Metres; largest gap between two ends to close",
        )
    ],
)
def snap_line_ends_together(
    context: RunContext, layer: Vector, distance: float
) -> Vector:
    """Move the ends of lines that are close to each other to the same place.

    Ends move to the place where most of them already are. A chain of ends that
    are each close to the next becomes one place, so choose a small distance.
    Lines that would shrink to a point are not changed. Ends are only snapped to
    other ends, not to the middle of lines.
    """
    ws = Workspace.of(context)
    parts = line_parts(ws, context, layer)
    if not r.count(ws, parts):
        return with_shapes(ws, context, layer, sql.SQL("a.geom"), "snapped")
    metric = ws.metric_srid(layer)
    # Each line gets the new place of its first and its last vertex.
    moved = ws.create_vector(
        sql.SQL(
            "WITH lines AS (SELECT p.fid, p.feature_id, p.part, p.closed,"
            " ST_GeometryN(p.geom, 1) AS geom FROM {parts} AS p),"
            " ends AS (SELECT l.fid, 0 AS which, ST_StartPoint(l.geom) AS geom"
            " FROM lines AS l UNION ALL SELECT l.fid, 1, ST_EndPoint(l.geom)"
            " FROM lines AS l),"
            " grouped AS (SELECT e.fid, e.which, e.geom, ST_ClusterWithinWin("
            "ST_Transform(e.geom, {metric}), {distance}) OVER () AS cluster"
            " FROM ends AS e),"
            " places AS (SELECT g.cluster, mode() WITHIN GROUP (ORDER BY g.geom)"
            " AS geom FROM grouped AS g GROUP BY g.cluster),"
            " target AS (SELECT g.fid, g.which, g.cluster, p.geom FROM grouped AS g"
            " JOIN places AS p ON p.cluster = g.cluster)"
            " SELECT l.fid, l.feature_id, l.part, CASE"
            " WHEN s.cluster = e.cluster AND NOT l.closed THEN l.geom"
            " ELSE ST_SetPoint(ST_SetPoint(l.geom, 0, s.geom), -1, e.geom)"
            " END AS geom FROM lines AS l"
            " JOIN target AS s ON s.fid = l.fid AND s.which = 0"
            " JOIN target AS e ON e.fid = l.fid AND e.which = 1"
        ).format(
            parts=ws.relation(parts),
            metric=sql.Literal(metric),
            distance=sql.Literal(distance),
        ),
        srid=layer.srid,
    )
    changed = r.fetch(
        ws,
        sql.SQL(
            "SELECT count(*) FROM {} AS a JOIN {} AS o ON o.fid = a.fid"
            " WHERE NOT ST_OrderingEquals(a.geom, o.geom)"
        ).format(ws.relation(moved), ws.relation(parts)),
    )[0][0]
    context.log(f"{changed} lines changed")
    return with_shapes(
        ws,
        context,
        layer,
        sql.SQL("u.geom"),
        "snapped",
        joins=sql.SQL(
            "JOIN (SELECT m.feature_id, ST_Collect(ST_GeometryN(m.geom, 1)"
            " ORDER BY m.part) AS geom FROM {} AS m GROUP BY m.feature_id) AS u"
            " ON u.feature_id = a.fid"
        ).format(ws.relation(moved)),
    )


@tools.tool(
    "dissolve_pseudo_nodes",
    "Dissolve pseudo nodes",
    inputs=[LINES],
    outputs=[r.RESULT],
    params=[
        Param(
            "fields",
            "text",
            "",
            help=f"{r.FIELDS_HELP}, that have to be equal to join lines",
        )
    ],
)
def dissolve_pseudo_nodes(context: RunContext, layer: Vector, fields: str) -> Vector:
    """Join lines where exactly two of them meet end to end.

    The result has only the fields that you list; without any, lines are joined
    whatever their attributes are. Lines with other values do not count when the
    ends at a place are counted.
    """
    ws = Workspace.of(context)
    r.require(layer, r.LINES, what="layer")
    names = r.field_names(fields)
    keys = [r.comparable(ws.column(layer, n), identifier("a", n)) for n in names]
    columns = r.new_columns(
        {name: identifier("s", f"k{i}") for i, name in enumerate(names)}, []
    )
    grouped = sql.Composed(
        [
            sql.SQL(", {} AS {}").format(key, sql.Identifier(f"k{i}"))
            for i, key in enumerate(keys)
        ]
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT d.geom {} FROM (SELECT ST_LineMerge(ST_Collect(p.geom)) AS geom {}"
            " FROM {} AS a CROSS JOIN LATERAL"
            " ST_Dump(ST_CollectionExtract(a.geom, 2)) AS p {}) AS s"
            " CROSS JOIN LATERAL ST_Dump(s.geom) AS d"
        ).format(
            columns,
            grouped,
            ws.relation(layer),
            sql.SQL("GROUP BY {}").format(sql.SQL(", ").join(keys))
            if keys
            else sql.SQL(""),
        ),
        srid=layer.srid,
        name=f"{layer.name} joined",
        context=context,
    )


# --- coverages


def valid_coverage(
    ws: Workspace, context: RunContext, layer: Vector
) -> tuple[Vector, int]:
    """Return valid polygons, and the system to measure them in, in metres."""
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    if not r.count(ws, layer):
        raise ToolError(f"{r.label(layer, 'The input')} has no features")
    return layer, ws.metric_srid(layer)


def require_coverage(ws: Workspace, layer: Vector) -> None:
    """Raise if neighbours overlap or have different vertices."""
    bad = r.fetch(
        ws,
        sql.SQL(
            "SELECT count(s.edges) FROM (SELECT ST_CoverageInvalidEdges(a.geom)"
            " OVER () AS edges FROM {} AS a) AS s"
        ).format(ws.relation(layer)),
    )[0][0]
    if bad:
        raise ToolError(
            f"{bad} polygons overlap or do not match the borders of their"
            ' neighbours; use "Clean coverage" first'
        )


_MERGE: dict[str, LiteralString] = {
    "longest border": "MERGE_LONGEST_BORDER",
    "largest": "MERGE_MAX_AREA",
    "smallest": "MERGE_MIN_AREA",
    "first": "MERGE_MIN_INDEX",
}


@tools.tool(
    "clean_coverage",
    "Clean coverage",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[
        Param(
            "gap_width",
            "number",
            0,
            minimum=0,
            help="Metres; gaps up to this width are added to a neighbour",
        ),
        Param(
            "overlaps_to",
            "choice",
            "longest border",
            choices=tuple(_MERGE),
            help="Which polygon gets an overlap",
        ),
    ],
)
def clean_coverage(
    context: RunContext, layer: Vector, gap_width: float, overlaps_to: str
) -> Vector:
    """Make the borders of neighbouring polygons match.

    Overlaps are given to one polygon, narrow gaps are closed, and neighbours
    get the same vertices. Vertices that are almost at the same place are
    snapped together. Polygons that are covered by others can disappear.
    """
    ws = Workspace.of(context)
    layer, metric = valid_coverage(ws, context, layer)
    version = r.fetch(ws, sql.SQL("SELECT postgis_geos_version()"))[0][0]
    numbers = [int(n) for n in version.split("-")[0].split(".")[:2]]
    if numbers < [3, 14]:
        raise ToolError(
            f"This tool needs GEOS 3.14 in the database; it has {version}. Use"
            ' "Delete overlaps" and "Fill gaps" instead'
        )
    return with_shapes(
        ws,
        context,
        layer,
        # The coverage functions drop the coordinate system.
        sql.SQL("ST_Transform(ST_SetSRID(c.geom, {}), {})").format(
            sql.Literal(metric), sql.Literal(layer.srid)
        ),
        "clean",
        joins=sql.SQL(
            "JOIN (SELECT s.fid, ST_CoverageClean(ST_Transform(s.geom, {}), {}, -1,"
            " {}) OVER () AS geom FROM (SELECT o.fid, o.geom FROM {} AS o ORDER BY"
            " o.fid) AS s) AS c ON c.fid = a.fid"
        ).format(
            sql.Literal(metric),
            sql.Literal(gap_width),
            sql.Literal(_MERGE[overlaps_to]),
            ws.relation(layer),
        ),
    )


@tools.tool(
    "simplify_coverage",
    "Simplify coverage",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[
        Param(
            "tolerance",
            "number",
            minimum=0,
            help="Metres; details smaller than about this size are removed",
        ),
        Param(
            "outer_border",
            "boolean",
            True,
            help="Also simplify borders without a neighbour",
        ),
    ],
)
def simplify_coverage(
    context: RunContext, layer: Vector, tolerance: float, outer_border: bool
) -> Vector:
    """Remove details from polygons without opening gaps between neighbours.

    A shared border is simplified once, so both polygons keep the same line.
    The borders have to match first: use "Clean coverage" if they do not.
    """
    ws = Workspace.of(context)
    layer, metric = valid_coverage(ws, context, layer)
    require_coverage(ws, layer)
    return with_shapes(
        ws,
        context,
        layer,
        # The coverage functions drop the coordinate system.
        sql.SQL("ST_Transform(ST_SetSRID(c.geom, {}), {})").format(
            sql.Literal(metric), sql.Literal(layer.srid)
        ),
        "simplified",
        joins=sql.SQL(
            "JOIN (SELECT s.fid, ST_CoverageSimplify(ST_Transform(s.geom, {}), {}, {})"
            " OVER () AS geom FROM {} AS s) AS c ON c.fid = a.fid"
        ).format(
            sql.Literal(metric),
            sql.Literal(tolerance),
            sql.Literal(outer_border),
            ws.relation(layer),
        ),
    )


@tools.tool(
    "dissolve_coverage",
    "Dissolve coverage",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[
        Param(
            "fields",
            "text",
            "",
            help=f"{r.FIELDS_HELP}; one feature for each combination of their"
            " values, or one for all if empty",
        )
    ],
)
def dissolve_coverage(context: RunContext, layer: Vector, fields: str) -> Vector:
    """Merge neighbouring polygons quickly by removing their shared borders.

    The borders have to match: the tool stops if they do not. Use "Dissolve" for
    other layers, or "Clean coverage" first. The result has the listed fields.
    """
    ws = Workspace.of(context)
    names = r.field_names(fields)
    keys = [r.comparable(ws.column(layer, n), identifier("a", n)) for n in names]
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    require_coverage(ws, layer)
    return ws.create_vector(
        sql.SQL("SELECT ST_CoverageUnion(a.geom) AS geom {} FROM {} AS a {}").format(
            r.new_columns(dict(zip(names, keys, strict=True)), []),
            ws.relation(layer),
            sql.SQL("GROUP BY {}").format(sql.SQL(", ").join(keys))
            if keys
            else sql.SQL(""),
        ),
        srid=layer.srid,
        name=f"{layer.name} dissolved",
        context=context,
    )


@tools.tool(
    "topological_colouring",
    "Topological colouring",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
)
def topological_colouring(context: RunContext, layer: Vector) -> Vector:
    """Number polygons so that neighbours never have the same number.

    The field "colour" starts at 1; use it for the symbols of the layer. Few
    colours are used, but not always the fewest possible. Polygons that only
    meet at a corner can have the same colour.
    """
    ws = Workspace.of(context)
    source, shape = r.usable(ws, context, layer, only=r.POLYGONS)
    shapes = ws.create_vector(
        sql.SQL("SELECT a.fid, {} AS geom FROM {}").format(shape, source),
        srid=layer.srid,
    )
    pairs = r.fetch(
        ws,
        sql.SQL(
            "SELECT a.fid, o.fid FROM {t} AS a JOIN {t} AS o ON a.fid <> o.fid"
            " AND ST_Intersects(a.geom, o.geom)"
            " WHERE ST_Dimension(ST_Intersection(a.geom, o.geom)) > 0"
        ).format(t=ws.relation(shapes)),
    )
    ids = r.fetch(ws, sql.SQL("SELECT a.fid FROM {} AS a").format(ws.relation(shapes)))
    colours = colour([row[0] for row in ids], pairs)
    context.log(f"{max(colours.values(), default=0)} colours")
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {} {} FROM {} AS a LEFT JOIN"
            " unnest(%(ids)s::bigint[], %(colours)s::integer[]) AS c(fid, colour)"
            " ON c.fid = a.fid"
        ).format(
            attributes,
            r.new_columns({"colour": sql.SQL("c.colour")}, names),
            ws.relation(layer),
        ),
        {"ids": list(colours), "colours": list(colours.values())},
        srid=layer.srid,
        name=f"{layer.name} coloured",
        context=context,
    )


def colour(ids: list[int], pairs: list[tuple[int, int]]) -> dict[int, int]:
    """Give each id a number from 1 that differs from those of its neighbours.

    Works from the node with the most neighbours to the one with the fewest, and
    takes the lowest number that is free.

    Args:
        ids: All nodes.
        pairs: Neighbours, in both directions.
    """
    neighbours: dict[int, set[int]] = {i: set() for i in ids}
    for first, second in pairs:
        neighbours[first].add(second)
    colours: dict[int, int] = {}
    for node in sorted(ids, key=lambda i: (-len(neighbours[i]), i)):
        used = {colours[n] for n in neighbours[node] if n in colours}
        number = 1
        while number in used:
            number += 1
        colours[node] = number
    return colours
