"""Vector geometry: outlines made from the features of a layer.

Points are in ``vector_points``, simplifying and moving in ``vector_edits``, lines in
``vector_lines`` and ``vector_routes``, polygons in ``vector_polygons``, geometry types
in ``vector_types`` and measurements in ``vector_measures``.
"""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    GROUP,
    LAYER,
    LINES,
    POINTS,
    POLYGONS,
    RESULT,
    added_fields,
    aggregate,
    is_metric,
    metric_of,
    moved_point,
    number,
    number_list,
    numeric_field,
    reshape,
    reshape_parts,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

SEGMENTS = Param(
    "segments", "integer", 8, minimum=1, maximum=100, help="Per quarter circle"
)


@tools.tool(
    "buffer",
    "Buffer",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("distance", "number", help="Metres; negative values shrink polygons"),
        SEGMENTS,
        Param(
            "cap",
            "choice",
            "round",
            choices=("round", "flat", "square"),
            help="Shape of the ends of lines, and of buffers of points",
        ),
        Param(
            "join",
            "choice",
            "round",
            choices=("round", "mitre", "bevel"),
            help="Shape of the corners",
        ),
        Param("dissolve", "boolean", False, help="Merge all buffers into one"),
    ],
)
def buffer(
    context: RunContext,
    layer: Vector,
    distance: float,
    segments: int,
    cap: str,
    join: str,
    dissolve: bool,
) -> Vector:
    """Create the area within a distance of each feature.

    Distances are true metres: layers in degrees or Web Mercator are measured in
    the UTM zone in their middle.
    """
    ws = Workspace.of(context)
    metric = ws.metric_srid(layer)
    context.log(f"Measuring in EPSG:{metric}")
    shape = sql.SQL("ST_Buffer(ST_Transform(a.geom, {}), {}, {})").format(
        sql.Literal(metric),
        sql.Literal(distance),
        sql.Literal(f"quad_segs={segments} endcap={cap} join={join}"),
    )
    back = sql.SQL("ST_Transform({}, {})")
    srid = sql.Literal(layer.srid)
    if dissolve:
        query = sql.SQL("SELECT {} AS geom FROM {} AS a").format(
            back.format(sql.SQL("ST_Union({})").format(shape), srid),
            ws.relation(layer),
        )
    else:
        attributes, _ = ws.attributes(layer, "a")
        query = sql.SQL("SELECT a.fid, {} AS geom {} FROM {} AS a").format(
            back.format(shape, srid), attributes, ws.relation(layer)
        )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} buffer", context=context
    )


@tools.tool(
    "variable_buffer_by_field",
    "Variable buffer by field",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("distance_field", "field", help="Field of the layer, in metres"),
        Param("factor", "number", 1.0, help="The field's values are multiplied by it"),
        SEGMENTS,
    ],
)
def variable_buffer_by_field(
    context: RunContext,
    layer: Vector,
    distance_field: str,
    factor: float,
    segments: int,
) -> Vector:
    """Create a buffer whose distance is read from a field.

    Features without a distance are left out, and so are points and lines whose
    distance is zero or less. Negative distances shrink polygons.
    """
    distance = numeric_field(Workspace.of(context), layer, "a", distance_field)
    return reshape(
        context,
        layer,
        "buffer",
        "ST_Buffer({g}, {distance} * {factor}, {segments})",
        metric=True,
        distance=distance,
        factor=factor,
        segments=segments,
    )


@tools.tool(
    "multi_ring_buffer",
    "Multi-ring buffer",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "distances",
            "text",
            "100, 200, 300",
            help="Metres, separated by commas, with a point for decimals",
        ),
        Param(
            "rings",
            "boolean",
            True,
            help="Cut the smaller areas out of the larger ones",
        ),
        Param(
            "dissolve",
            "boolean",
            True,
            help="One ring around all features, not one around each",
        ),
        SEGMENTS,
    ],
)
def multi_ring_buffer(
    context: RunContext,
    layer: Vector,
    distances: str,
    rings: bool,
    dissolve: bool,
    segments: int,
) -> Vector:
    """Create concentric rings at set distances.

    The field ``distance`` has the outer distance of a ring in metres. The first
    ring includes the features themselves.
    """
    steps = sorted(set(number_list("distances", distances)))
    if steps[0] <= 0 or len(steps) > 100:
        raise ToolError("distances: expected up to 100 numbers above zero")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    parts = {
        "area": sql.SQL("ST_Buffer({}, r.distance, {})").format(
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            sql.Literal(segments),
        ),
        "layer": ws.relation(layer),
        "steps": sql.SQL(", ").join(sql.SQL("({})").format(number(s)) for s in steps),
    }
    if dissolve:
        attributes, names = sql.Composed([]), []
        areas = sql.SQL(
            "SELECT 1 AS fid, r.distance, ST_Union({area}) AS geom FROM {layer} AS a"
            " CROSS JOIN (VALUES {steps}) AS r(distance) GROUP BY r.distance"
        ).format(**parts)
        source = sql.SQL("areas AS s")
    else:
        attributes, names = ws.attributes(layer, "a")
        areas = sql.SQL(
            "SELECT a.fid, r.distance, {area} AS geom FROM {layer} AS a"
            " CROSS JOIN (VALUES {steps}) AS r(distance)"
        ).format(**parts)
        source = sql.SQL("areas AS s JOIN {} AS a ON a.fid = s.fid").format(
            ws.relation(layer)
        )
    shape = sql.SQL("s.geom")
    if rings:
        shape = sql.SQL(
            "coalesce(ST_Difference(s.geom, lag(s.geom) OVER"
            " (PARTITION BY s.fid ORDER BY s.distance)), s.geom)"
        )
    return ws.create_vector(
        sql.SQL(
            "WITH areas AS ({}) SELECT {} AS geom {} {} FROM {}"
            " ORDER BY s.fid, s.distance"
        ).format(
            areas,
            transformed(shape, metric, layer.srid),
            attributes,
            added_fields(names, {"distance": "s.distance"}, {}),
            source,
        ),
        srid=layer.srid,
        name=f"{layer.name} rings",
        context=context,
    )


@tools.tool(
    "single_sided_buffer",
    "Single-sided buffer",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("distance", "number", minimum=0, help="Metres"),
        Param(
            "side",
            "choice",
            "left",
            choices=("left", "right"),
            help="Seen in the direction of the line",
        ),
        SEGMENTS,
        Param(
            "join",
            "choice",
            "round",
            choices=("round", "mitre", "bevel"),
            help="Shape of the corners",
        ),
    ],
)
def single_sided_buffer(
    context: RunContext,
    layer: Vector,
    distance: float,
    side: str,
    segments: int,
    join: str,
) -> Vector:
    """Create the area on one side of each line.

    The ends are flat. Where a line bends sharply the area can also touch its
    other side.
    """
    return reshape_parts(
        context,
        layer,
        f"{side} buffer",
        "line",
        "ST_Buffer(ST_Force2D({p}), {distance}, {style})",
        result="polygon",
        metric=True,
        merge=True,
        distance=distance,
        style=sql.Literal(f"quad_segs={segments} join={join} side={side}"),
    )


@tools.tool(
    "wedge_buffer",
    "Wedge buffer",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "azimuth",
            "number",
            0.0,
            minimum=-360,
            maximum=360,
            help="Middle of the wedge, in degrees clockwise from north",
        ),
        Param("width", "number", 45.0, minimum=1, maximum=359, help="Degrees"),
        Param("radius", "number", help="Metres", minimum=0.001),
        Param(
            "inner_radius",
            "number",
            0.0,
            minimum=0,
            help="Metres; the part nearer to the point is left out",
        ),
        Param(
            "azimuth_field",
            "field",
            None,
            help="Field of the layer that is used instead of the azimuth",
        ),
    ],
)
def wedge_buffer(
    context: RunContext,
    layer: Vector,
    azimuth: float,
    width: float,
    radius: float,
    inner_radius: float,
    azimuth_field: str | None,
) -> Vector:
    """Create a sector around each point, such as the view of a camera.

    North is grid north if the layer's coordinate system is in metres, and true
    north otherwise.
    """
    if inner_radius >= radius:
        raise ToolError("The inner radius must be smaller than the radius")
    ws = Workspace.of(context)
    middle: sql.Composable = number(azimuth)
    if azimuth_field is not None:
        middle = numeric_field(ws, layer, "a", azimuth_field)
    steps = max(4, round(width / 3))
    planar = is_metric(ws, layer.srid)
    centre = sql.SQL("ST_Force2D(d.geom)")

    def arc(distance: float, start: float, step: float) -> sql.Composed:
        bearing = sql.SQL("({} + {} + i.n * {})").format(
            middle, number(start), number(step)
        )
        point = moved_point(planar, layer.srid, centre, number(distance), bearing)
        return sql.SQL(
            "ARRAY(SELECT {} FROM generate_series(0, {}) AS i(n) ORDER BY i.n)"
        ).format(point, sql.Literal(steps))

    outer = arc(radius, -width / 2, width / steps)
    if inner_radius > 0:
        inner: sql.Composable = arc(inner_radius, width / 2, -width / steps)
    else:
        inner = sql.SQL("ARRAY[{}]").format(centre)
    return reshape_parts(
        context,
        layer,
        "wedges",
        "point",
        "ST_MakePolygon(ST_AddPoint(ST_MakeLine({outer} || {inner}), ({outer})[1]))",
        result="polygon",
        merge=True,
        outer=outer,
        inner=inner,
    )


@tools.tool("convex_hull", "Convex hull", inputs=[LAYER], outputs=[RESULT], params=[])
def convex_hull(context: RunContext, layer: Vector) -> Vector:
    """Create the smallest convex polygon around each feature.

    Features without an area around them, such as single points and straight lines,
    are left out. Use "Convex hull of layer" for one hull around all points.
    """
    return reshape(
        context, layer, "hull", "ST_CollectionExtract(ST_ConvexHull({g}), 3)"
    )


@tools.tool(
    "convex_hull_of_layer",
    "Convex hull of layer",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[GROUP],
)
def convex_hull_of_layer(
    context: RunContext, layer: Vector, field: str | None
) -> Vector:
    """Create one convex polygon around all features, or around each group.

    The field ``count`` has the number of features in it. Groups need at least
    three points that are not on one line.
    """
    return aggregate(
        context,
        layer,
        "hull",
        "ST_CollectionExtract(ST_ConvexHull(ST_Collect({g})), 3)",
        field=field,
    )


CONVEXITY = Param(
    "convexity",
    "number",
    0.3,
    minimum=0,
    maximum=1,
    help="0 is the tightest hull, 1 the convex hull",
)
HOLES = Param("holes", "boolean", False, help="The hull may have holes")


@tools.tool(
    "concave_hull",
    "Concave hull",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[CONVEXITY, HOLES],
)
def concave_hull(
    context: RunContext, layer: Vector, convexity: float, holes: bool
) -> Vector:
    """Create a tighter hull around each feature that may bend inwards.

    It is made from the vertices of a feature. Features without an area around
    them, such as single points, are left out.
    """
    return reshape(
        context,
        layer,
        "hull",
        "ST_CollectionExtract(ST_ConcaveHull({g}, {convexity}, {holes}), 3)",
        convexity=convexity,
        holes=holes,
    )


@tools.tool(
    "concave_hull_of_layer",
    "Concave hull of layer",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[CONVEXITY, HOLES, GROUP],
)
def concave_hull_of_layer(
    context: RunContext,
    layer: Vector,
    convexity: float,
    holes: bool,
    field: str | None,
) -> Vector:
    """Create one hull that may bend inwards around all features, or each group.

    The field ``count`` has the number of features in it.
    """
    return aggregate(
        context,
        layer,
        "hull",
        "ST_CollectionExtract("
        "ST_ConcaveHull(ST_Collect({g}), {convexity}, {holes}), 3)",
        field=field,
        convexity=convexity,
        holes=holes,
    )


@tools.tool("bounding_boxes", "Bounding boxes", inputs=[LAYER], outputs=[RESULT])
def bounding_boxes(context: RunContext, layer: Vector) -> Vector:
    """Create the rectangle around each feature.

    The sides follow the axes of the layer's coordinate system. Features without
    width or height, such as single points, are left out.
    """
    return reshape(context, layer, "boxes", "ST_CollectionExtract(ST_Envelope({g}), 3)")


@tools.tool(
    "oriented_minimum_bounding_box",
    "Oriented minimum bounding box",
    inputs=[LAYER],
    outputs=[RESULT],
)
def oriented_minimum_bounding_box(context: RunContext, layer: Vector) -> Vector:
    """Create the smallest rectangle around each feature, in any direction.

    Features without an area around them, such as single points, are left out.
    """
    return reshape(
        context,
        layer,
        "boxes",
        "ST_CollectionExtract(ST_OrientedEnvelope({g}), 3)",
        metric=True,
    )


@tools.tool(
    "minimum_enclosing_circle",
    "Minimum enclosing circle",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[SEGMENTS],
)
def minimum_enclosing_circle(
    context: RunContext, layer: Vector, segments: int
) -> Vector:
    """Create the smallest circle around each feature.

    The field ``radius`` has its radius in metres. Single points are left out. The
    outline runs slightly outside the exact circle, more so with few segments.
    """
    return reshape(
        context,
        layer,
        "circles",
        "ST_CollectionExtract(ST_MinimumBoundingCircle({g}, {segments}), 3)",
        metric=True,
        fields={"radius": "(ST_MinimumBoundingRadius({g})).radius"},
        segments=segments,
    )


@tools.tool(
    "maximum_inscribed_circle",
    "Maximum inscribed circle",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[SEGMENTS],
)
def maximum_inscribed_circle(
    context: RunContext, layer: Vector, segments: int
) -> Vector:
    """Create the largest circle that fits inside each polygon.

    The field ``radius`` has its radius in metres. The position is exact to about a
    thousandth of the size of the feature.
    """
    return reshape(
        context,
        layer,
        "inner circles",
        "ST_Buffer(c.center, c.radius, {segments})",
        kinds=["polygon"],
        metric=True,
        joins="CROSS JOIN LATERAL"
        " ST_MaximumInscribedCircle(ST_CollectionExtract({g}, 3)) AS c",
        fields={"radius": "c.radius"},
        segments=segments,
    )


@tools.tool(
    "largest_empty_circle",
    "Largest empty circle",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[SEGMENTS],
)
def largest_empty_circle(context: RunContext, layer: Vector, segments: int) -> Vector:
    """Create the largest circle between the features that contains none of them.

    Its centre lies within the convex hull of the layer. The field ``radius`` has
    its radius in metres.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom, c.radius FROM"
            " (SELECT ST_Collect({}) AS geom FROM {} AS a) AS s"
            " CROSS JOIN LATERAL ST_LargestEmptyCircle(s.geom) AS c"
            " WHERE c.radius > 0"
        ).format(
            transformed(
                sql.SQL("ST_Buffer(c.center, c.radius, {})").format(
                    sql.Literal(segments)
                ),
                metric,
                layer.srid,
            ),
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            ws.relation(layer),
        ),
        srid=layer.srid,
        name=f"{layer.name} empty circle",
        context=context,
    )


@tools.tool(
    "simplified_polygon_hull",
    "Simplified polygon hull",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "vertices",
            "number",
            0.3,
            minimum=0,
            maximum=1,
            help="Share of the vertices to keep: 0 is the simplest outline, 1 all",
        ),
        Param(
            "side",
            "choice",
            "outside",
            choices=("outside", "inside"),
            help="The new outline contains the polygon, or lies within it",
        ),
    ],
)
def simplified_polygon_hull(
    context: RunContext, layer: Vector, vertices: float, side: str
) -> Vector:
    """Create a simpler outline that lies fully outside or inside each polygon."""
    return reshape(
        context,
        layer,
        "outline",
        "ST_SimplifyPolygonHull(ST_CollectionExtract({g}, 3), {vertices}, {outer})",
        kinds=["polygon"],
        vertices=vertices,
        outer=side == "outside",
    )


@tools.tool(
    "layer_extent",
    "Layer extent",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[GROUP],
)
def layer_extent(context: RunContext, layer: Vector, field: str | None) -> Vector:
    """Create the rectangle that covers the whole layer, or each group.

    The sides follow the axes of the layer's coordinate system. The field ``count``
    has the number of features in it.
    """
    return aggregate(
        context,
        layer,
        "extent",
        "ST_CollectionExtract(ST_SetSRID(ST_Extent({g})::geometry, {srid}), 3)",
        field=field,
        srid=layer.srid,
    )


@tools.tool("boundary", "Boundary", inputs=[LAYER], outputs=[RESULT])
def boundary(context: RunContext, layer: Vector) -> Vector:
    """Create the boundary of each feature.

    For polygons these are all rings as lines, for lines the end points. Closed
    lines and points have no boundary and are left out.
    """
    return reshape(context, layer, "boundary", "ST_Boundary({g})")


@tools.tool("exterior_ring", "Exterior ring", inputs=[POLYGONS], outputs=[RESULT])
def exterior_ring(context: RunContext, layer: Vector) -> Vector:
    """Create the outer ring of each polygon as a line, without its holes.

    A feature with several parts gets a line with several parts.
    """
    return reshape_parts(
        context, layer, "outer rings", "polygon", "ST_ExteriorRing({p})", result="line"
    )
