"""Vector geometry: points made from the features of a layer."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    GROUP,
    LAYER,
    LINES,
    PART,
    POINTS,
    POLYGONS,
    RESULT,
    STATIONS,
    aggregate,
    check_amount,
    check_type,
    explode,
    metric_of,
    number_list,
    reshape,
    total,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


@tools.tool("centroids", "Centroids", inputs=[LAYER], outputs=[RESULT])
def centroids(context: RunContext, layer: Vector) -> Vector:
    """Create the geometric centre of each feature.

    The centre of a curved or hollow shape can lie outside of it; use "Point on
    surface" if it has to be inside.
    """
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, ST_Centroid(a.geom) AS geom {} FROM {} AS a").format(
            attributes, ws.relation(layer)
        ),
        srid=layer.srid,
        name=f"{layer.name} centroids",
        context=context,
    )


@tools.tool("point_on_surface", "Point on surface", inputs=[LAYER], outputs=[RESULT])
def point_on_surface(context: RunContext, layer: Vector) -> Vector:
    """Create a point that lies on each feature, for example for labels.

    It is always on the feature, but not always near its middle. Features with
    several parts get one point.
    """
    return reshape(context, layer, "points", "ST_PointOnSurface({g})")


@tools.tool(
    "pole_of_inaccessibility",
    "Pole of inaccessibility",
    inputs=[POLYGONS],
    outputs=[RESULT],
)
def pole_of_inaccessibility(context: RunContext, layer: Vector) -> Vector:
    """Create the point inside each polygon that is farthest from its edge.

    It is the best place for a label. The field ``edge_distance`` has the distance
    to the edge in metres. The position is exact to about a thousandth of the size
    of the feature.
    """
    return reshape(
        context,
        layer,
        "poles",
        "c.center",
        kinds=["polygon"],
        metric=True,
        joins="CROSS JOIN LATERAL"
        " ST_MaximumInscribedCircle(ST_CollectionExtract({g}, 3)) AS c",
        fields={"edge_distance": "c.radius"},
    )


@tools.tool(
    "geometric_median",
    "Geometric median",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "of",
            "choice",
            "whole layer",
            choices=("whole layer", "each feature"),
            help="Each feature is only useful for points with several parts",
        ),
        GROUP,
    ],
)
def geometric_median(
    context: RunContext, layer: Vector, of: str, field: str | None
) -> Vector:
    """Create the point with the least total distance to a set of points.

    Points that lie far away move it less than they move the mean centre.
    """
    check_type(layer, "point")
    shape = "ST_GeometricMedian(ST_CollectionExtract({g}, 1))"
    if of == "each feature":
        if field is not None:
            raise ToolError("The field can only be used for the whole layer")
        return reshape(context, layer, "median", shape, metric=True)
    return aggregate(
        context,
        layer,
        "median",
        "ST_GeometricMedian(ST_CollectionExtract(ST_Collect({g}), 1))",
        field=field,
        metric=True,
    )


@tools.tool("extract_vertices", "Extract vertices", inputs=[LAYER], outputs=[RESULT])
def extract_vertices(context: RunContext, layer: Vector) -> Vector:
    """Create a point for every vertex, with the attributes of its feature.

    The fields ``part``, ``ring`` (polygons only, the outer ring is 1) and
    ``vertex`` have its position, counted from 1. Rings start and end with the same
    vertex, so that one appears twice.
    """
    return explode(
        context,
        layer,
        "vertices",
        "v.geom",
        joins="CROSS JOIN LATERAL ST_DumpPoints({p}) AS v",
        fields={
            "part": PART,
            "ring": "CASE WHEN ST_GeometryType({p}) = 'ST_Polygon' THEN v.path[1] END",
            "vertex": "coalesce(v.path[array_length(v.path, 1)], 1)",
        },
        order="v.path",
    )


@tools.tool(
    "extract_specific_vertices",
    "Extract specific vertices",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "vertices",
            "text",
            "1, -1",
            help="Numbers separated by commas; 1 is the first vertex, -1 the last",
        )
    ],
)
def extract_specific_vertices(
    context: RunContext, layer: Vector, vertices: str
) -> Vector:
    """Create points for the chosen vertices of each line or outer ring.

    Every part of a feature is counted by itself. Numbers that a part does not have
    are skipped.
    """
    check_type(layer, "line", "polygon")
    wanted = number_list("vertices", vertices)
    if any(v != int(v) or v == 0 or abs(v) > 1e9 for v in wanted):
        raise ToolError("vertices: expected whole numbers other than 0")
    return explode(
        context,
        layer,
        "vertices",
        "s.geom",
        joins="CROSS JOIN (VALUES {wanted}) AS w(position, vertex)"
        " CROSS JOIN LATERAL (SELECT ST_PointN(CASE ST_GeometryType({p})"
        " WHEN 'ST_Polygon' THEN ST_ExteriorRing({p})"
        " WHEN 'ST_LineString' THEN {p} END, w.vertex) AS geom) AS s",
        where="s.geom IS NOT NULL",
        fields={"part": PART, "vertex": "w.vertex"},
        order="w.position",
        wanted=sql.SQL(", ").join(
            sql.SQL("({}, {})").format(sql.Literal(i), sql.Literal(int(v)))
            for i, v in enumerate(wanted)
        ),
    )


@tools.tool("start_points", "Start points", inputs=[LINES], outputs=[RESULT])
def start_points(context: RunContext, layer: Vector) -> Vector:
    """Create the first point of each line.

    Lines with several parts get one point for each part.
    """
    return explode(context, layer, "start points", "ST_StartPoint({p})", kind="line")


@tools.tool("end_points", "End points", inputs=[LINES], outputs=[RESULT])
def end_points(context: RunContext, layer: Vector) -> Vector:
    """Create the last point of each line.

    Lines with several parts get one point for each part.
    """
    return explode(context, layer, "end points", "ST_EndPoint({p})", kind="line")


@tools.tool(
    "points_along_lines",
    "Points along lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("spacing", "number", minimum=0.001, help="Metres between the points"),
        Param(
            "offset",
            "number",
            0.0,
            minimum=0,
            help="Metres from the start of the line to the first point",
        ),
        Param("end", "boolean", False, help="Add a point at the end of the line"),
    ],
)
def points_along_lines(
    context: RunContext, layer: Vector, spacing: float, offset: float, end: bool
) -> Vector:
    """Create points at a fixed spacing along lines.

    The field ``distance`` has the distance from the start in metres. Each part of a
    line with several parts is measured by itself.
    """
    metric = metric_of(context, layer)
    length = total(Workspace.of(context), layer, metric, "ST_Length({g})")
    check_amount(length / spacing, "points")
    return explode(
        context,
        layer,
        "points",
        "ST_LineInterpolatePoint({p}, s.distance / l.length)",
        kind="line",
        joins=STATIONS,
        fields={"part": PART, "distance": "s.distance"},
        order="s.distance",
        metric=metric,
        spacing=spacing,
        offset=offset,
        end=end,
    )


@tools.tool(
    "interpolate_point_on_line",
    "Interpolate point on line",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "position",
            "number",
            50.0,
            minimum=0,
            help="Distance from the start of the line",
        ),
        Param(
            "unit",
            "choice",
            "percent",
            choices=("percent", "metres"),
            help="What the position is measured in",
        ),
    ],
)
def interpolate_point_on_line(
    context: RunContext, layer: Vector, position: float, unit: str
) -> Vector:
    """Create a point at a distance along each line, or at a share of its length.

    Lines that are too short get no point. Each part of a line with several parts is
    measured by itself. The field ``distance`` has the distance in metres.
    """
    if unit == "percent" and position > 100:
        raise ToolError("position: must be at most 100 percent")
    return explode(
        context,
        layer,
        "points",
        "ST_LineInterpolatePoint({p}, least(1, s.distance / l.length))",
        kind="line",
        joins="CROSS JOIN LATERAL (SELECT nullif(ST_Length({p}), 0) AS length) AS l"
        " CROSS JOIN LATERAL (SELECT CASE WHEN {percent}"
        " THEN l.length * {position} / 100 ELSE {position} END AS distance) AS s",
        where="s.distance <= l.length + 1e-6",
        fields={"part": PART, "distance": "s.distance"},
        metric=metric_of(context, layer),
        position=position,
        percent=unit == "percent",
    )


@tools.tool(
    "segment_midpoints",
    "Segment midpoints",
    inputs=[Port("layer", "vector", help="Line or polygon layer")],
    outputs=[RESULT],
)
def segment_midpoints(context: RunContext, layer: Vector) -> Vector:
    """Create a point in the middle of every segment of lines and polygons.

    The field ``length`` has the length of the segment in metres.
    """
    check_type(layer, "line", "polygon")
    return explode(
        context,
        layer,
        "midpoints",
        "ST_LineInterpolatePoint(s.geom, 0.5)",
        joins="CROSS JOIN LATERAL"
        " ST_DumpSegments(CASE WHEN ST_Dimension({p}) > 0 THEN {p} END) AS s",
        fields={"part": PART, "length": "ST_Length(s.geom)"},
        order="s.path",
        metric=metric_of(context, layer),
    )
