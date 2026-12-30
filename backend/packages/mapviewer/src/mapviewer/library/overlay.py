"""Vector overlay: cut, combine and compare the shapes of two or more layers."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

LAYER = Port("layer", "vector", help="Layer to process")
OVERLAY = Port("overlay", "vector", help="Polygons to compare the layer with")


def _cover(overlay: sql.Composable, shape: sql.Composable) -> sql.Composable:
    """Subquery ``u``: overlay features at one feature, merged; NULL if none.

    Only the features that touch it are merged, so the index does the work, and
    overlay features that overlap each other count once.
    """
    return sql.SQL(
        "CROSS JOIN LATERAL (SELECT ST_Union(m.geom) AS geom FROM {} AS m"
        " WHERE ST_Intersects(m.geom, {})) AS u"
    ).format(overlay, shape)


def _pairs(
    ws: Workspace, layer: Vector, overlay: Vector, attributes: sql.Composable
) -> sql.Composable:
    """Query for the shared part of every pair of features.

    Pieces of a lower dimension, such as a common border of two polygons, are
    left out. ``OFFSET 0`` keeps the intersection from being calculated twice.
    """
    return sql.SQL(
        "SELECT g.geom {} FROM {} AS a"
        " JOIN {} AS o ON ST_Intersects(a.geom, o.geom)"
        " CROSS JOIN LATERAL (SELECT ST_CollectionExtract("
        "ST_Intersection(a.geom, o.geom),"
        " LEAST(ST_Dimension(a.geom), ST_Dimension(o.geom)) + 1) AS geom"
        " OFFSET 0) AS g WHERE NOT ST_IsEmpty(g.geom)"
    ).format(attributes, ws.relation(layer), ws.relation(overlay))


def _rest(
    ws: Workspace,
    kept: Vector,
    other: Vector,
    attributes: sql.Composable,
    *,
    swapped: bool = False,
) -> sql.Composable:
    """Query for the parts of ``kept`` that ``other`` does not cover.

    The other layer is joined without any match, only to get its columns, with
    the right types and no values.

    Args:
        ws: Workspace of the run.
        kept: Layer whose parts are kept.
        other: Layer that is cut out.
        attributes: ``SELECT`` list with the aliases ``a`` and ``o``.
        swapped: Whether ``kept`` is the layer with the alias ``o``.
    """
    first: LiteralString = "o" if swapped else "a"
    second: LiteralString = "a" if swapped else "o"
    shape = sql.Identifier(first, "geom")
    return sql.SQL(
        "SELECT g.geom {attributes} FROM {kept} AS {first}"
        " LEFT JOIN {other} AS {second} ON false {cover}"
        " CROSS JOIN LATERAL (SELECT CASE WHEN u.geom IS NULL THEN {shape}"
        " ELSE {cut} END AS geom OFFSET 0) AS g WHERE NOT ST_IsEmpty(g.geom)"
    ).format(
        attributes=attributes,
        kept=ws.relation(kept),
        first=sql.Identifier(first),
        other=ws.relation(other),
        second=sql.Identifier(second),
        cover=_cover(ws.relation(other), shape),
        shape=shape,
        cut=_cut("Difference", shape, sql.SQL("u.geom")),
    )


def _cut(
    operation: LiteralString, shape: sql.Composable, other: sql.Composable
) -> sql.Composable:
    """Return an overlay of two geometries, with pieces like the first only."""
    return sql.SQL(
        "ST_CollectionExtract(ST_" + operation + "({a}, {o}), ST_Dimension({a}) + 1)"
    ).format(a=shape, o=other)


def _inside(shape: sql.Composable, area: sql.Composable) -> sql.Composable:
    """Return the part inside an area; what lies inside completely is unchanged."""
    return sql.SQL("CASE WHEN ST_CoveredBy({a}, {o}) THEN {a} ELSE {cut} END").format(
        a=shape, o=area, cut=_cut("Intersection", shape, area)
    )


def _prepare(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    overlay: Vector,
    *,
    polygons: bool = False,
) -> tuple[Vector, Vector]:
    """Return valid layers in the system of the first; the second has polygons.

    Args:
        ws: Workspace of the run.
        context: Gets messages.
        layer: First layer.
        overlay: Second layer.
        polygons: Whether the first layer has to have polygons as well.
    """
    only = r.POLYGONS if polygons else None
    return (
        r.aligned(ws, context, layer, layer.srid, valid=True, only=only),
        r.aligned(
            ws,
            context,
            overlay,
            layer.srid,
            valid=True,
            only=r.POLYGONS,
            what="overlay",
        ),
    )


def _union_all(*queries: sql.Composable) -> sql.Composable:
    return sql.SQL(" UNION ALL ").join(queries)


# --- cutting


@tools.tool("clip", "Clip", inputs=[LAYER, OVERLAY], outputs=[r.RESULT])
def clip(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Keep the parts of a layer that lie inside the overlay polygons.

    The overlay works like a cookie cutter: its attributes are not used, and
    features are not split at borders between its polygons. Use "Intersection"
    to get the attributes of both layers.
    """
    ws = Workspace.of(context)
    layer, overlay = _prepare(ws, context, layer, overlay)
    attributes, _ = ws.attributes(layer, "a")
    shape = sql.SQL("a.geom")
    query = sql.SQL(
        "SELECT a.fid, g.geom {} FROM {} AS a {}"
        " CROSS JOIN LATERAL (SELECT {} AS geom OFFSET 0) AS g"
        " WHERE NOT ST_IsEmpty(g.geom)"
    ).format(
        attributes,
        ws.relation(layer),
        _cover(ws.relation(overlay), shape),
        _inside(shape, sql.SQL("u.geom")),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} clip", context=context
    )


@tools.tool(
    "clip_by_extent",
    "Clip by extent",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[Param("extent", "extent", help="Rectangle on the map (EPSG:3857)")],
)
def clip_by_extent(
    context: RunContext, layer: Vector, extent: tuple[float, float, float, float]
) -> Vector:
    """Keep the parts of a layer that lie inside a rectangle on the map.

    The sides of the rectangle are straight on the map, so they can be slightly
    curved in the coordinate system of the layer.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    attributes, _ = ws.attributes(layer, "a")
    query = sql.SQL(
        "SELECT a.fid, g.geom {} FROM (SELECT {} AS geom) AS o"
        " JOIN {} AS a ON ST_Intersects(a.geom, o.geom)"
        " CROSS JOIN LATERAL (SELECT {} AS geom OFFSET 0) AS g"
        " WHERE NOT ST_IsEmpty(g.geom)"
    ).format(
        attributes,
        r.extent_polygon(ws, layer, extent),
        ws.relation(layer),
        _inside(sql.SQL("a.geom"), sql.SQL("o.geom")),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} clip", context=context
    )


@tools.tool("difference", "Difference", inputs=[LAYER, OVERLAY], outputs=[r.RESULT])
def difference(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Remove the parts of a layer that are covered by the overlay polygons.

    Features that are covered completely are left out.
    """
    ws = Workspace.of(context)
    layer, overlay = _prepare(ws, context, layer, overlay)
    attributes, _ = ws.attributes(layer, "a")
    fid = sql.Composed([sql.SQL(", a.fid"), attributes])
    return ws.create_vector(
        _rest(ws, layer, overlay, fid),
        srid=layer.srid,
        name=f"{layer.name} difference",
        context=context,
    )


@tools.tool(
    "erase_inside_buffer",
    "Erase inside buffer",
    inputs=[LAYER, Port("near", "vector", help="Features to keep a distance from")],
    outputs=[r.RESULT],
    params=[Param("distance", "number", minimum=0, help="Metres")],
)
def erase_inside_buffer(
    context: RunContext, layer: Vector, near: Vector, distance: float
) -> Vector:
    """Remove the parts of a layer that are near the features of another layer.

    Round corners are drawn with 16 segments per quarter circle, so up to 0.12 %
    of the distance can remain there.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    near = r.aligned(ws, context, near, layer.srid, valid=True, what="near")
    near = space.near(ws, context, near)
    other = space.other(sql.SQL("m.geom"))
    attributes, _ = ws.attributes(layer, "a")
    query = sql.SQL(
        "SELECT a.fid, g.geom {attributes} FROM {layer} AS a"
        " CROSS JOIN LATERAL (SELECT ST_Union({zone}) AS geom FROM {near} AS m"
        " WHERE ST_DWithin({other}, {shape}, {distance})) AS u"
        " CROSS JOIN LATERAL (SELECT CASE WHEN u.geom IS NULL THEN a.geom"
        " ELSE {cut} END AS geom OFFSET 0) AS g WHERE NOT ST_IsEmpty(g.geom)"
    ).format(
        attributes=attributes,
        layer=ws.relation(layer),
        zone=space.back(
            sql.SQL("ST_Buffer({}, {}, 'quad_segs=16')::geometry").format(
                other, sql.Literal(distance)
            )
        ),
        near=ws.relation(near),
        other=other,
        shape=space.shape(sql.SQL("a.geom")),
        distance=sql.Literal(distance),
        cut=_cut("Difference", sql.SQL("a.geom"), sql.SQL("u.geom")),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} erased", context=context
    )


# --- combining


def _intersect(ws: Workspace, context: RunContext, a: Vector, o: Vector) -> Vector:
    attributes, _ = r.pair_attributes(ws, a, o)
    return ws.create_vector(
        _pairs(ws, a, o, attributes),
        srid=a.srid,
        name=f"{a.name} intersection",
        context=context,
    )


def _unite(ws: Workspace, context: RunContext, a: Vector, o: Vector) -> Vector:
    attributes, _ = r.pair_attributes(ws, a, o)
    return ws.create_vector(
        _union_all(
            _pairs(ws, a, o, attributes),
            _rest(ws, a, o, attributes),
            _rest(ws, o, a, attributes, swapped=True),
        ),
        srid=a.srid,
        name=f"{a.name} union",
        context=context,
    )


@tools.tool(
    "intersection",
    "Intersection",
    inputs=[LAYER, Port("overlay", "vector", help="Second layer, of any type")],
    outputs=[r.RESULT],
)
def intersection(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Create the shared part of each pair of features, with all attributes.

    Where features overlap within one of the layers, the result has a feature
    for each pair. Shared borders and corners of polygons are left out; for
    points where lines cross, use "Line intersections".
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    overlay = r.aligned(ws, context, overlay, layer.srid, valid=True, what="overlay")
    return _intersect(ws, context, layer, overlay)


@tools.tool(
    "symmetrical_difference",
    "Symmetrical difference",
    inputs=[LAYER, OVERLAY],
    outputs=[r.RESULT],
)
def symmetrical_difference(
    context: RunContext, layer: Vector, overlay: Vector
) -> Vector:
    """Create the parts that only one of two polygon layers covers.

    The result has the fields of both layers; those of the other layer are
    empty.
    """
    ws = Workspace.of(context)
    layer, overlay = _prepare(ws, context, layer, overlay, polygons=True)
    attributes, _ = r.pair_attributes(ws, layer, overlay)
    return ws.create_vector(
        _union_all(
            _rest(ws, layer, overlay, attributes),
            _rest(ws, overlay, layer, attributes, swapped=True),
        ),
        srid=layer.srid,
        name=f"{layer.name} symmetrical difference",
        context=context,
    )


@tools.tool("union", "Union", inputs=[LAYER, OVERLAY], outputs=[r.RESULT])
def union(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Split two polygon layers at their overlaps and keep all parts.

    Shared parts get the attributes of both layers, with a feature for each
    pair. The fields of the other layer are empty for parts that only one layer
    covers. Overlaps within one layer are not split; use "Self-union" for that.
    To merge features into one, use "Dissolve".
    """
    ws = Workspace.of(context)
    layer, overlay = _prepare(ws, context, layer, overlay, polygons=True)
    return _unite(ws, context, layer, overlay)


@tools.tool("identity", "Identity", inputs=[LAYER, OVERLAY], outputs=[r.RESULT])
def identity(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Split a layer at the borders of the overlay polygons and keep all parts.

    Parts inside the overlay also get its attributes, with a feature for each
    overlay polygon there. Parts of the overlay outside the layer are left out.
    """
    ws = Workspace.of(context)
    layer, overlay = _prepare(ws, context, layer, overlay)
    attributes, _ = r.pair_attributes(ws, layer, overlay)
    return ws.create_vector(
        _union_all(
            _pairs(ws, layer, overlay, attributes),
            _rest(ws, layer, overlay, attributes),
        ),
        srid=layer.srid,
        name=f"{layer.name} identity",
        context=context,
    )


@tools.tool(
    "update",
    "Update",
    inputs=[LAYER, Port("overlay", "vector", help="Polygons with the new state")],
    outputs=[r.RESULT],
)
def update(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Replace the covered parts of a polygon layer with the overlay polygons.

    Fields with the same name are used for both layers; if their types differ,
    they become a type that holds all values. Other fields are empty for the
    layer that lacks them.
    """
    ws = Workspace.of(context)
    layer, overlay = _prepare(ws, context, layer, overlay, polygons=True)
    types = r.merged_types(ws, [layer, overlay])
    first = r.new_columns(r.values_as(ws, layer, "a", types), [])
    second = r.new_columns(r.values_as(ws, overlay, "o", types), [])
    return ws.create_vector(
        _union_all(
            _rest(ws, layer, overlay, first),
            sql.SQL("SELECT o.geom {} FROM {} AS o").format(
                second, ws.relation(overlay)
            ),
        ),
        srid=layer.srid,
        name=f"{layer.name} update",
        context=context,
    )


LAYERS = Port("layers", "vector", many=True, help="At least two layers")


def _several(layers: list[Vector]) -> tuple[Vector, list[Vector]]:
    if len(layers) < 2:
        raise ToolError("Choose at least two layers")
    return layers[0], layers[1:]


@tools.tool(
    "multiple_intersection",
    "Multiple intersection",
    inputs=[LAYERS],
    outputs=[r.RESULT],
)
def multiple_intersection(context: RunContext, layers: list[Vector]) -> Vector:
    """Create the parts that several layers share, with the attributes of all.

    Where features overlap within a layer, the result has a feature for each
    combination.
    """
    ws = Workspace.of(context)
    first, others = _several(layers)
    result = r.aligned(ws, context, first, first.srid, valid=True)
    for i, other in enumerate(others, 1):
        other = r.aligned(ws, context, other, first.srid, valid=True)
        result = _intersect(ws, context, result, other)
        context.progress(i / len(others))
    return result


@tools.tool(
    "multiple_difference",
    "Multiple difference",
    inputs=[
        Port(
            "layers",
            "vector",
            many=True,
            help="The first layer is kept; polygons of all others are cut out",
        )
    ],
    outputs=[r.RESULT],
)
def multiple_difference(context: RunContext, layers: list[Vector]) -> Vector:
    """Remove the parts of the first layer that any of the others covers."""
    result, others = _several(layers)
    for i, other in enumerate(others, 1):
        result = difference.function(context, result, other)
        context.progress(i / len(others))
    return result


@tools.tool("multiple_union", "Multiple union", inputs=[LAYERS], outputs=[r.RESULT])
def multiple_union(context: RunContext, layers: list[Vector]) -> Vector:
    """Split several polygon layers at their overlaps and keep all parts.

    Works like "Union", with the fields of all layers.
    """
    ws = Workspace.of(context)
    first, others = _several(layers)
    result = first
    for i, other in enumerate(others, 1):
        result, other = _prepare(ws, context, result, other, polygons=True)
        result = _unite(ws, context, result, other)
        context.progress(i / len(others))
    return result


# --- splitting


def _split(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    blades: Vector,
    blade: LiteralString,
    condition: LiteralString,
) -> Vector:
    """Cut lines and polygons along lines.

    Args:
        ws: Workspace of the run.
        context: Gets messages.
        layer: Valid lines or polygons.
        blades: Layer to cut with, in the same system.
        blade: Line made from a feature ``m`` of it.
        condition: Which of its features cut ``a``, besides intersecting it.
    """
    attributes, _ = ws.attributes(layer, "a")
    # ST_Split fails for a line that runs along the cutting line, so the stretches
    # they share are taken out first and added as pieces of their own. It also fails
    # for polygons with heights if a piece has none of the old corners; so these are
    # made from the lines, whose union has a height for all points. The heights are
    # those of the layer.
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, g.geom {attributes} FROM {layer} AS a"
            " CROSS JOIN LATERAL (SELECT ST_Union(ST_Force2D({blade})) AS geom"
            " FROM {blades} AS m WHERE ST_Intersects(m.geom, a.geom)"
            " AND {condition}) AS u"
            " CROSS JOIN LATERAL (SELECT a.geom"
            " WHERE u.geom IS NULL OR ST_Dimension(a.geom) = 0"
            " UNION ALL SELECT d.geom FROM ST_Dump(CASE WHEN ST_Dimension(a.geom) = 2"
            " THEN ST_Polygonize(ARRAY[ST_Union(ST_Boundary(a.geom),"
            " u.geom)]) END) AS d"
            " WHERE ST_Intersects(ST_PointOnSurface(d.geom), a.geom)"
            " UNION ALL SELECT d.geom FROM (SELECT ST_CollectionExtract("
            "ST_Difference(a.geom, u.geom), 2) AS geom"
            " WHERE ST_Dimension(a.geom) = 1 AND u.geom IS NOT NULL) AS x"
            " CROSS JOIN LATERAL ST_Dump(CASE WHEN ST_IsEmpty(x.geom)"
            " OR ST_Relate(x.geom, u.geom, '1********') THEN x.geom"
            " ELSE ST_Split(x.geom, u.geom) END) AS d"
            " UNION ALL SELECT d.geom FROM ST_Dump(CASE WHEN ST_Dimension(a.geom) = 1"
            " THEN ST_CollectionExtract(ST_Intersection(a.geom, u.geom), 2) END) AS d"
            ") AS g"
        ).format(
            attributes=attributes,
            layer=ws.relation(layer),
            blade=sql.SQL(blade),
            blades=ws.relation(blades),
            condition=sql.SQL(condition),
        ),
        srid=layer.srid,
        name=f"{layer.name} split",
        context=context,
    )


_LAYER_TO_SPLIT = Port("layer", "vector", help="Lines or polygons to cut")


@tools.tool(
    "split_with_lines",
    "Split with lines",
    inputs=[_LAYER_TO_SPLIT, Port("lines", "vector", help="Lines to cut along")],
    outputs=[r.RESULT],
)
def split_with_lines(context: RunContext, layer: Vector, lines: Vector) -> Vector:
    """Cut lines or polygons along the lines of another layer.

    Every piece becomes a feature with the attributes of the original. A polygon
    is only cut by lines that cross it completely. Lines that cross themselves
    are also cut at that place, if a cutting line touches them.
    """
    ws = Workspace.of(context)
    r.require(layer, r.LINES, r.POLYGONS, what="layer")
    lines = r.aligned(ws, context, lines, layer.srid, only=r.LINES, what="lines")
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    return _split(ws, context, layer, lines, "m.geom", "true")


@tools.tool(
    "split_with_polygon_boundaries",
    "Split with polygon boundaries",
    inputs=[
        _LAYER_TO_SPLIT,
        Port("polygons", "vector", help="Polygons whose borders cut"),
    ],
    outputs=[r.RESULT],
)
def split_with_polygon_boundaries(
    context: RunContext, layer: Vector, polygons: Vector
) -> Vector:
    """Cut lines or polygons along the borders of polygons, holes included.

    Every piece becomes a feature with the attributes of the original. Pieces
    inside and outside the polygons are both kept.
    """
    ws = Workspace.of(context)
    r.require(layer, r.LINES, r.POLYGONS, what="layer")
    layer, polygons = _prepare(ws, context, layer, polygons)
    return _split(ws, context, layer, polygons, "ST_Boundary(m.geom)", "true")


@tools.tool("self_union", "Self-union", inputs=[LAYER], outputs=[r.RESULT])
def self_union(context: RunContext, layer: Vector) -> Vector:
    """Split the polygons of a layer where they overlap each other.

    Where polygons overlap, the result has one identical piece for each of
    them, with its attributes. Remove the extra ones with "Delete duplicate
    geometries", or use "Flatten overlaps by priority" instead.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    return _split(
        ws,
        context,
        layer,
        layer,
        "ST_Boundary(m.geom)",
        "m.fid <> a.fid AND ST_Relate(m.geom, a.geom, 'T********')",
    )


def remove_covered(
    ws: Workspace, context: RunContext, layer: Vector, wins: sql.Composable, name: str
) -> Vector:
    """Cut out of each polygon ``a`` those polygons ``m`` that win over it.

    Args:
        ws: Workspace of the run.
        context: Gets messages.
        layer: Polygons.
        wins: Condition that decides every pair in one direction.
        name: Name of the result.
    """
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, g.geom {attributes} FROM {layer} AS a"
            " CROSS JOIN LATERAL (SELECT ST_Union(m.geom) AS geom FROM {layer} AS m"
            " WHERE m.fid <> a.fid AND ST_Intersects(m.geom, a.geom)"
            " AND ST_Relate(m.geom, a.geom, 'T********') AND {wins}) AS u"
            " CROSS JOIN LATERAL (SELECT CASE WHEN u.geom IS NULL THEN a.geom"
            " ELSE {cut} END AS geom OFFSET 0) AS g WHERE NOT ST_IsEmpty(g.geom)"
        ).format(
            attributes=attributes,
            layer=ws.relation(layer),
            wins=wins,
            cut=_cut("Difference", sql.SQL("a.geom"), sql.SQL("u.geom")),
        ),
        srid=layer.srid,
        name=name,
        context=context,
    )


@tools.tool(
    "flatten_overlaps_by_priority",
    "Flatten overlaps by priority",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param("priority_field", "field", help="Field that decides which polygon wins"),
        Param(
            "wins",
            "choice",
            "highest",
            choices=("highest", "lowest"),
            help="Which priority stays on top where features overlap",
        ),
    ],
)
def flatten_overlaps_by_priority(
    context: RunContext, layer: Vector, priority_field: str, wins: str
) -> Vector:
    """Give each overlap to the polygon with the highest or lowest value.

    The part is cut out of the other polygons. With equal values the feature
    with the lower id wins; polygons without a value lose. Polygons that are
    covered completely are left out.
    """
    ws = Workspace.of(context)
    column = ws.column(layer, priority_field)
    mine = r.comparable(column, identifier("a", priority_field))
    other = r.comparable(column, identifier("m", priority_field))
    compared: LiteralString = "{o} > {a}" if wins == "highest" else "{o} < {a}"
    condition = sql.SQL(
        "(({o} IS NOT NULL AND ({a} IS NULL OR " + compared + "))"
        " OR ({o} IS NOT DISTINCT FROM {a} AND m.fid < a.fid))"
    ).format(a=mine, o=other)
    return remove_covered(ws, context, layer, condition, f"{layer.name} flat")


# --- lines


@tools.tool(
    "line_intersections",
    "Line intersections",
    inputs=[
        Port("layer", "vector", help="Lines"),
        Port("other", "vector", help="Lines to cross; can be the same layer"),
    ],
    outputs=[r.RESULT],
)
def line_intersections(context: RunContext, layer: Vector, other: Vector) -> Vector:
    """Create a point wherever lines of two layers cross or touch.

    The points have the attributes of both lines. Stretches where lines run on
    top of each other give no points. If the same layer is given twice, each
    pair is used once, and crossings of a line with itself are left out.
    """
    ws = Workspace.of(context)
    same = layer.table == other.table
    layer = r.aligned(ws, context, layer, layer.srid, only=r.LINES)
    other = r.aligned(ws, context, other, layer.srid, only=r.LINES, what="other")
    attributes, _ = r.pair_attributes(ws, layer, other)
    query = sql.SQL(
        "SELECT d.geom {} FROM {} AS a JOIN {} AS o ON ST_Intersects(a.geom, o.geom)"
        " {} CROSS JOIN LATERAL ST_Dump("
        "ST_CollectionExtract(ST_Intersection(a.geom, o.geom), 1)) AS d"
    ).format(
        attributes,
        ws.relation(layer),
        ws.relation(other),
        sql.SQL("AND a.fid < o.fid" if same else ""),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} intersections", context=context
    )


# --- areas


@tools.tool(
    "overlap_analysis",
    "Overlap analysis",
    inputs=[
        Port("layer", "vector", help="Polygons to measure"),
        Port("overlays", "vector", many=True, help="Polygon layers that cover them"),
    ],
    outputs=[r.RESULT],
)
def overlap_analysis(
    context: RunContext, layer: Vector, overlays: list[Vector]
) -> Vector:
    """Calculate how much of each polygon the overlay layers cover.

    Adds two fields for each overlay layer: the covered area in square metres,
    and its share in percent. Where polygons of an overlay overlap each other,
    the area counts once.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POLYGONS, what="layer")
    space = r.Space.of(ws, layer.srid)
    source, shape = r.usable(ws, context, layer, only=r.POLYGONS)
    attributes, names = ws.attributes(layer, "a")
    joins: list[sql.Composable] = []
    values: dict[str, sql.Composable] = {}
    for i, overlay in enumerate(overlays, 1):
        name = r.label(overlay, f"overlay {i}")
        while f"{name}_area" in values:
            name += "_2"
        overlay = r.aligned(
            ws, context, overlay, layer.srid, valid=True, only=r.POLYGONS
        )
        alias = sql.Identifier(f"c{i}")
        joins.append(
            sql.SQL(
                "CROSS JOIN LATERAL (SELECT coalesce({area}, 0) AS area FROM"
                " (SELECT ST_Union(m.geom) AS geom FROM {overlay} AS m"
                " WHERE ST_Intersects(m.geom, {shape})) AS u OFFSET 0) AS {alias}"
            ).format(
                area=space.area(_cut("Intersection", shape, sql.SQL("u.geom"))),
                overlay=ws.relation(overlay),
                shape=shape,
                alias=alias,
            )
        )
        area = sql.SQL("{}.area").format(alias)
        values[f"{name}_area"] = area
        values[f"{name}_percent"] = sql.SQL("100 * {} / NULLIF({}, 0)").format(
            area, space.area(shape)
        )
    query = sql.SQL("SELECT a.fid, a.geom {} {} FROM {} {}").format(
        attributes,
        r.new_columns(values, names),
        source,
        sql.SQL(" ").join(joins),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} overlap", context=context
    )


@tools.tool(
    "tabulate_intersection",
    "Tabulate intersection",
    inputs=[
        Port("layer", "vector", help="Polygons that form the zones"),
        Port("overlay", "vector", help="Polygons that form the classes"),
    ],
    outputs=[Port("result", "table")],
    params=[
        Param(
            "zone_field",
            "field",
            None,
            help="Field of the first layer with the zone; the feature id if empty",
        ),
        Param(
            "class_field",
            "field",
            None,
            help="Field of the overlay with the class; the feature id if empty",
        ),
    ],
)
def tabulate_intersection(
    context: RunContext,
    layer: Vector,
    overlay: Vector,
    zone_field: str | None,
    class_field: str | None,
) -> Table:
    """Calculate the area of each class in each zone.

    The table has a row for every combination that occurs, with the area in
    square metres and the share of the zone in percent. Where polygons of one
    class overlap, the area counts once. Use "Pivot" to turn the classes
    into columns.
    """
    ws = Workspace.of(context)
    zone, class_ = (
        r.comparable(ws.column(data, name), identifier(alias, name))
        if name
        else sql.SQL(alias + ".fid")
        for data, name, alias in (
            (layer, zone_field, "a"),
            (overlay, class_field, "o"),
        )
    )
    space = r.Space.of(ws, layer.srid)
    layer, overlay = _prepare(ws, context, layer, overlay, polygons=True)
    query = sql.SQL(
        "WITH parts AS (SELECT {zone} AS zone, {class_} AS class,"
        " ST_CollectionExtract(ST_Intersection(a.geom, ST_Union(o.geom)), 3) AS geom"
        " FROM {layer} AS a JOIN {overlay} AS o ON ST_Intersects(a.geom, o.geom)"
        " GROUP BY a.fid, a.geom, 1, 2),"
        " areas AS (SELECT p.zone, p.class, sum({part}) AS area FROM parts AS p"
        " GROUP BY 1, 2),"
        " zones AS (SELECT {zone} AS zone, sum({whole}) AS area FROM {layer} AS a"
        " GROUP BY 1)"
        " SELECT areas.zone, areas.class, areas.area,"
        " 100 * areas.area / NULLIF(zones.area, 0) AS percent"
        " FROM areas JOIN zones ON zones.zone IS NOT DISTINCT FROM areas.zone"
        " WHERE areas.area > 0 ORDER BY 1, 2"
    ).format(
        zone=zone,
        class_=class_,
        layer=ws.relation(layer),
        overlay=ws.relation(overlay),
        part=space.area(sql.SQL("p.geom")),
        whole=space.area(sql.SQL("a.geom")),
    )
    return ws.create_table(query, name=f"{layer.name} areas by class")


@tools.tool(
    "areal_interpolation",
    "Areal interpolation",
    inputs=[
        Port("layer", "vector", help="Polygons that get the values"),
        Port("source", "vector", help="Polygons with known totals"),
    ],
    outputs=[r.RESULT],
    params=[
        Param(
            "source_fields",
            "text",
            help="Number fields of the source with totals, separated by commas",
        )
    ],
)
def areal_interpolation(
    context: RunContext, layer: Vector, source: Vector, source_fields: str
) -> Vector:
    """Estimate totals, such as inhabitants, for other polygons.

    The total of each source polygon is spread evenly over its area; each
    polygon gets the share that it covers. Only use fields with totals, not
    averages or densities. Parts of the source outside the layer are not
    counted, so the sum can be smaller.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POLYGONS, what="layer")
    fields = r.field_names(source_fields)
    if not fields:
        raise ToolError("source_fields: enter at least one field")
    for name in fields:
        r.number_column(ws, source, name)
    space = r.Space.of(ws, layer.srid)
    known = r.aligned(
        ws, context, source, layer.srid, valid=True, only=r.POLYGONS, what="source"
    )
    table, shape = r.usable(ws, context, layer, only=r.POLYGONS)
    attributes, names = ws.attributes(layer, "a")
    sums = [
        sql.SQL("sum(({})::double precision * p.share) AS {}").format(
            identifier("o", name), sql.Identifier(f"s{i}")
        )
        for i, name in enumerate(fields)
    ]
    values: dict[str, sql.Composable] = {
        name: sql.Identifier("e", f"s{i}") for i, name in enumerate(fields)
    }
    query = sql.SQL(
        "SELECT a.fid, a.geom {attributes} {values} FROM {table}"
        " CROSS JOIN LATERAL (SELECT {sums} FROM {known} AS o"
        " CROSS JOIN LATERAL (SELECT {part} / NULLIF({whole}, 0) AS share"
        " OFFSET 0) AS p WHERE ST_Intersects(o.geom, {shape})) AS e"
    ).format(
        attributes=attributes,
        values=r.new_columns(values, names),
        table=table,
        sums=sql.SQL(", ").join(sums),
        known=ws.relation(known),
        part=space.area(_cut("Intersection", sql.SQL("o.geom"), shape)),
        whole=space.area(sql.SQL("o.geom")),
        shape=shape,
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} estimated", context=context
    )
