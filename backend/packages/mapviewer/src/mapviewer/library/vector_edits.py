"""Vector geometry: simplify, smooth, move and turn features."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    LAYER,
    LINES,
    POINTS,
    RESULT,
    check_amount,
    explode,
    is_metric,
    metric_of,
    moved_point,
    number,
    numeric_field,
    reshape,
    reshape_parts,
    total,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

# --- simplify, smooth and densify


@tools.tool(
    "simplify_douglas_peucker",
    "Simplify (Douglas-Peucker)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "tolerance",
            "number",
            1.0,
            minimum=0,
            help="Metres; the outline moves by at most this much",
        )
    ],
)
def simplify_douglas_peucker(
    context: RunContext, layer: Vector, tolerance: float
) -> Vector:
    """Remove vertices that change the shape by less than the tolerance.

    Polygons stay valid. Features are simplified one by one, so gaps and overlaps can
    appear between polygons that share a border.
    """
    return reshape(
        context,
        layer,
        "simplified",
        "ST_SimplifyPreserveTopology({g}, {tolerance})",
        metric=True,
        tolerance=tolerance,
    )


@tools.tool(
    "simplify_visvalingam_whyatt",
    "Simplify (Visvalingam-Whyatt)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "area",
            "number",
            10.0,
            minimum=0,
            help="Square metres; vertices whose triangle with their two neighbours"
            " is smaller are removed",
        )
    ],
)
def simplify_visvalingam_whyatt(
    context: RunContext, layer: Vector, area: float
) -> Vector:
    """Remove the vertices that matter least for the shape.

    The result often looks more natural than with Douglas-Peucker, but polygons can
    become invalid, and gaps can appear between polygons that share a border.
    """
    return reshape(
        context,
        layer,
        "simplified",
        "ST_SimplifyVW({g}, {area})",
        metric=True,
        area=area,
    )


@tools.tool(
    "fast_simplify",
    "Fast simplify",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("tolerance", "number", 1.0, minimum=0, help="Metres"),
        Param(
            "keep_small",
            "boolean",
            True,
            help="Keep features that are smaller than the tolerance",
        ),
    ],
)
def fast_simplify(
    context: RunContext, layer: Vector, tolerance: float, keep_small: bool
) -> Vector:
    """Remove vertices quickly, for display.

    Polygons can become invalid, for example cross themselves. Use "Simplify
    (Douglas-Peucker)" if the result is analysed further.
    """
    return reshape(
        context,
        layer,
        "simplified",
        "ST_Simplify({g}, {tolerance}, {keep})",
        metric=True,
        tolerance=tolerance,
        keep=keep_small,
    )


@tools.tool(
    "smooth_chaikin",
    "Smooth (Chaikin)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "iterations",
            "integer",
            2,
            minimum=1,
            maximum=5,
            help="Each one rounds more and about doubles the number of vertices",
        ),
        Param(
            "keep_first_vertex",
            "boolean",
            False,
            help="Do not round the vertex where the outline of a polygon starts",
        ),
    ],
)
def smooth_chaikin(
    context: RunContext, layer: Vector, iterations: int, keep_first_vertex: bool
) -> Vector:
    """Round lines and polygons by cutting their corners.

    The result lies inside of the corners, so convex polygons become a little smaller.
    Lines keep their end points.
    """
    return reshape(
        context,
        layer,
        "smoothed",
        "ST_ChaikinSmoothing({g}, {iterations}, {first})",
        iterations=iterations,
        first=keep_first_vertex,
    )


@tools.tool(
    "smooth_catmull_rom",
    "Smooth (Catmull-Rom)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "segments",
            "integer",
            5,
            minimum=2,
            maximum=50,
            help="Pieces that each segment is replaced with",
        )
    ],
)
def smooth_catmull_rom(context: RunContext, layer: Vector, segments: int) -> Vector:
    """Draw a smooth curve through the vertices of lines and polygons.

    All original vertices stay. Between them the curve can swing out a little. Lines and
    outlines with fewer than four vertices stay as they are.
    """
    return reshape(
        context,
        layer,
        "smoothed",
        "ST_CatmullRomSmoothing({g}, {segments})",
        segments=segments,
    )


@tools.tool(
    "densify_by_interval",
    "Densify by interval",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("interval", "number", minimum=0.001, help="Longest segment, in metres")
    ],
)
def densify_by_interval(context: RunContext, layer: Vector, interval: float) -> Vector:
    """Add vertices, so that no segment is longer than the interval.

    The shape stays the same. This helps before a layer with long straight lines is
    moved to another coordinate system.
    """
    length = total(
        Workspace.of(context),
        layer,
        metric_of(context, layer),
        "ST_Length({g}) + ST_Perimeter({g})",
    )
    check_amount(length / interval, "vertices")
    return reshape(
        context,
        layer,
        "densified",
        "ST_Segmentize({g}, {interval})",
        metric=True,
        interval=interval,
    )


@tools.tool(
    "snap_points_to_grid",
    "Snap points to grid",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("size", "number", minimum=0.000001, help="Metres between grid lines")
    ],
)
def snap_points_to_grid(context: RunContext, layer: Vector, size: float) -> Vector:
    """Move every vertex to the nearest point of a grid.

    Lines and polygons that collapse to a point are left out, and polygons can become
    invalid; "Reduce precision" keeps them valid. The grid starts at the origin of
    the coordinate system used for measuring.
    """
    return reshape(
        context,
        layer,
        "snapped",
        "ST_SnapToGrid({g}, {size})",
        metric=True,
        size=size,
    )


@tools.tool(
    "reduce_precision",
    "Reduce precision",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "size",
            "number",
            minimum=1e-12,
            help="In the units of the layer: 0.01 rounds to centimetres if they are"
            " metres; for degrees, 0.000001 is about 10 cm",
        )
    ],
)
def reduce_precision(context: RunContext, layer: Vector, size: float) -> Vector:
    """Round all coordinates and keep polygons valid.

    Parts that are smaller than the rounding are left out.
    """
    return reshape(
        context, layer, "rounded", "ST_ReducePrecision({g}, {size})", size=size
    )


@tools.tool(
    "remove_duplicate_vertices",
    "Remove duplicate vertices",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "tolerance",
            "number",
            0.0,
            minimum=0,
            help="Metres; vertices this close to the one before are removed too",
        )
    ],
)
def remove_duplicate_vertices(
    context: RunContext, layer: Vector, tolerance: float
) -> Vector:
    """Remove vertices that repeat the one before.

    With the tolerance 0 only exact repetitions are removed.
    """
    return reshape(
        context,
        layer,
        "cleaned",
        "ST_RemoveRepeatedPoints({g}, {tolerance})",
        metric=tolerance > 0,
        tolerance=tolerance,
    )


@tools.tool(
    "remove_small_parts",
    "Remove small parts",
    inputs=[Port("layer", "vector", help="Line or polygon layer")],
    outputs=[RESULT],
    params=[
        Param(
            "width",
            "number",
            minimum=0,
            help="Metres from west to east; 0 to look at the height only",
        ),
        Param(
            "height",
            "number",
            minimum=0,
            help="Metres from south to north; 0 to look at the width only",
        ),
    ],
)
def remove_small_parts(
    context: RunContext, layer: Vector, width: float, height: float
) -> Vector:
    """Remove parts and holes of polygons, and parts of lines, that are too small.

    A part is removed if its width or its height is smaller than the limit. Features
    that have no parts left are left out. Points stay.
    """
    return reshape(
        context,
        layer,
        "large parts",
        "ST_RemoveSmallParts({g}, {width}, {height})",
        metric=True,
        width=width,
        height=height,
    )


# --- transform and move


@tools.tool(
    "translate",
    "Translate",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("east", "number", 0.0, help="Metres; negative values move west"),
        Param("north", "number", 0.0, help="Metres; negative values move south"),
        Param("up", "number", 0.0, help="Added to Z values, if there are any"),
    ],
)
def translate(
    context: RunContext, layer: Vector, east: float, north: float, up: float
) -> Vector:
    """Move all features by the same offset.

    North is the grid north of the coordinate system used for measuring.
    """
    return reshape(
        context,
        layer,
        "moved",
        "ST_Translate({g}, {east}, {north}, {up})",
        metric=True,
        east=east,
        north=north,
        up=up,
    )


AROUND = Param(
    "around",
    "choice",
    "centre of each feature",
    choices=("centre of each feature", "centre of the layer", "point"),
    help="The centre of the layer is the middle of its extent",
)
AROUND_X = Param(
    "x", "number", None, help="Of the point, in the coordinate system of the layer"
)
AROUND_Y = Param(
    "y", "number", None, help="Of the point, in the coordinate system of the layer"
)


def _fixed_point(
    context: RunContext, layer: Vector, around: str, x: float | None, y: float | None
) -> sql.Composable:
    """Return the point that stays in place, in the system of the metric tools."""
    ws = Workspace.of(context)
    metric = ws.metric_srid(layer)
    geom = transformed(sql.Identifier("a", "geom"), layer.srid, metric)
    if around == "centre of each feature":
        return sql.SQL("ST_Centroid({})").format(geom)
    if around == "point":
        if x is None or y is None:
            raise ToolError("Enter x and y of the point")
        point = sql.SQL("ST_SetSRID(ST_MakePoint({}, {}), {})").format(
            number(x), number(y), sql.Literal(layer.srid)
        )
        return transformed(point, layer.srid, metric)
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT (ST_XMin(e) + ST_XMax(e)) / 2, (ST_YMin(e) + ST_YMax(e)) / 2"
                " FROM (SELECT ST_Extent({}) AS e FROM {} AS a) AS s"
            ).format(geom, ws.relation(layer))
        ).fetchone()
    if row is None or row[0] is None:
        raise ToolError(f"{layer.name or 'The input'} has no features")
    return sql.SQL("ST_SetSRID(ST_MakePoint({}, {}), {})").format(
        number(row[0]), number(row[1]), sql.Literal(metric)
    )


@tools.tool(
    "rotate",
    "Rotate",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("angle", "number", help="Degrees, clockwise"),
        AROUND,
        AROUND_X,
        AROUND_Y,
    ],
)
def rotate(
    context: RunContext,
    layer: Vector,
    angle: float,
    around: str,
    x: float | None,
    y: float | None,
) -> Vector:
    """Turn features around their own centre, the centre of the layer or a point."""
    return reshape(
        context,
        layer,
        "rotated",
        "ST_Rotate({g}, radians({angle}), {origin})",
        metric=True,
        angle=-angle,
        origin=_fixed_point(context, layer, around, x, y),
    )


@tools.tool(
    "scale",
    "Scale",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "x_factor", "number", 2.0, help="2 doubles the width, -1 mirrors features"
        ),
        Param(
            "y_factor", "number", 2.0, help="2 doubles the height, -1 mirrors features"
        ),
        AROUND,
        AROUND_X,
        AROUND_Y,
    ],
)
def scale(
    context: RunContext,
    layer: Vector,
    x_factor: float,
    y_factor: float,
    around: str,
    x: float | None,
    y: float | None,
) -> Vector:
    """Enlarge or shrink features around a centre.

    The centre is that of each feature, of the layer, or a point; it stays in place.
    """
    if x_factor == 0 or y_factor == 0:
        raise ToolError("The factors must not be 0")
    return reshape(
        context,
        layer,
        "scaled",
        "ST_Affine({g}, {fx}, 0, 0, {fy},"
        " (1 - {fx}) * ST_X(o.geom), (1 - {fy}) * ST_Y(o.geom))",
        metric=True,
        joins="CROSS JOIN LATERAL (SELECT {origin} AS geom) AS o",
        fx=x_factor,
        fy=y_factor,
        origin=_fixed_point(context, layer, around, x, y),
    )


@tools.tool(
    "affine_transform",
    "Affine transform",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("a", "number", 1.0, help="Share of x in the new x"),
        Param("b", "number", 0.0, help="Share of y in the new x"),
        Param("c", "number", 0.0, help="Added to the new x"),
        Param("d", "number", 0.0, help="Share of x in the new y"),
        Param("e", "number", 1.0, help="Share of y in the new y"),
        Param("f", "number", 0.0, help="Added to the new y"),
    ],
)
def affine_transform(
    context: RunContext,
    layer: Vector,
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    f: float,
) -> Vector:
    """Scale, rotate, shear and move in one step, for example a local drawing.

    New x = a * x + b * y + c, new y = d * x + e * y + f. The coordinates are those
    of the layer, in its own units. Z values stay as they are.
    """
    if a * e - b * d == 0:
        raise ToolError("With these numbers all features would become flat")
    return reshape(
        context,
        layer,
        "transformed",
        "ST_Affine({g}, {a}, {b}, {d}, {e}, {c}, {f})",
        a=a,
        b=b,
        c=c,
        d=d,
        e=e,
        f=f,
    )


@tools.tool("swap_x_and_y", "Swap X and Y", inputs=[LAYER], outputs=[RESULT])
def swap_x_and_y(context: RunContext, layer: Vector) -> Vector:
    """Exchange the coordinates, for layers that appear in the wrong place.

    This happens when latitude and longitude, or easting and northing, were read in
    the wrong order.
    """
    return reshape(context, layer, "swapped", "ST_FlipCoordinates({g})")


@tools.tool(
    "reverse_line_direction",
    "Reverse line direction",
    inputs=[LINES],
    outputs=[RESULT],
)
def reverse_line_direction(context: RunContext, layer: Vector) -> Vector:
    """Reverse the order of the vertices, so that lines start at their end.

    The order of the parts of a line with several parts stays the same.
    """
    return reshape(context, layer, "reversed", "ST_Reverse({g})", kinds=["line"])


@tools.tool(
    "project_points",
    "Project points",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param("distance", "number", 100.0, help="Metres"),
        Param(
            "bearing", "number", 0.0, help="Degrees clockwise from north; 90 is east"
        ),
        Param(
            "distance_field",
            "field",
            None,
            help="Field of the layer that is used instead of the distance",
        ),
        Param(
            "bearing_field",
            "field",
            None,
            help="Field of the layer that is used instead of the bearing",
        ),
    ],
)
def project_points(
    context: RunContext,
    layer: Vector,
    distance: float,
    bearing: float,
    distance_field: str | None,
    bearing_field: str | None,
) -> Vector:
    """Move points by a distance in a direction.

    North is grid north if the layer's coordinate system is in metres, and true
    north otherwise. Points without a distance or bearing are left out.
    """
    ws = Workspace.of(context)
    far: sql.Composable = number(distance)
    if distance_field is not None:
        far = numeric_field(ws, layer, "a", distance_field)
    angle: sql.Composable = number(bearing)
    if bearing_field is not None:
        angle = numeric_field(ws, layer, "a", bearing_field)
    return reshape_parts(
        context,
        layer,
        "projected",
        "point",
        "{moved}",
        moved=moved_point(
            is_metric(ws, layer.srid), layer.srid, sql.SQL("d.geom"), far, angle
        ),
    )


@tools.tool(
    "array_of_translated_features",
    "Array of translated features",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "copies", "integer", 5, minimum=1, maximum=10_000, help="For each feature"
        ),
        Param("east", "number", 0.0, help="Metres from one copy to the next"),
        Param("north", "number", 0.0, help="Metres from one copy to the next"),
        Param("original", "boolean", True, help="Include the original as copy 0"),
    ],
)
def array_of_translated_features(
    context: RunContext,
    layer: Vector,
    copies: int,
    east: float,
    north: float,
    original: bool,
) -> Vector:
    """Copy each feature several times, always one step further.

    The field ``copy`` has the number of the copy.
    """
    if east == 0 and north == 0:
        raise ToolError("Enter a step to the east or north")
    ws = Workspace.of(context)
    check_amount(total(ws, layer, layer.srid, "1") * copies, "features")
    return reshape(
        context,
        layer,
        "copies",
        "ST_Translate({g}, i.n * {east}, i.n * {north})",
        metric=True,
        joins="CROSS JOIN generate_series({first}, {last}) AS i(n)",
        fields={"copy": "i.n"},
        first=0 if original else 1,
        last=copies,
        east=east,
        north=north,
    )


JOIN = Param(
    "join",
    "choice",
    "round",
    choices=("round", "mitre", "bevel"),
    help="Shape of the corners",
)
OFFSET: LiteralString = "ST_OffsetCurve({p}, {distance}, {style})"


@tools.tool(
    "offset_lines",
    "Offset lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("distance", "number", minimum=0.001, help="Metres"),
        Param(
            "side",
            "choice",
            "left",
            choices=("left", "right"),
            help="Seen in the direction of the line",
        ),
        JOIN,
    ],
)
def offset_lines(
    context: RunContext, layer: Vector, distance: float, side: str, join: str
) -> Vector:
    """Create a parallel line at a distance on one side.

    Lines that bend more tightly than the distance can lose parts or disappear.
    """
    return reshape_parts(
        context,
        layer,
        "offset",
        "line",
        OFFSET,
        metric=True,
        distance=distance if side == "left" else -distance,
        style=sql.Literal(f"quad_segs=8 join={join}"),
    )


@tools.tool(
    "array_of_offset_lines",
    "Array of offset lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param("count", "integer", 3, minimum=1, maximum=1000, help="On each side"),
        Param("spacing", "number", minimum=0.001, help="Metres between the lines"),
        Param(
            "side",
            "choice",
            "both",
            choices=("both", "left", "right"),
            help="Seen in the direction of the line",
        ),
        JOIN,
    ],
)
def array_of_offset_lines(
    context: RunContext,
    layer: Vector,
    count: int,
    spacing: float,
    side: str,
    join: str,
) -> Vector:
    """Create several parallel lines next to each line.

    The field ``offset`` has the distance in metres: positive on the left, negative
    on the right. The original line is not included.
    """
    ws = Workspace.of(context)
    check_amount(total(ws, layer, layer.srid, "1") * count * 2, "lines")
    return explode(
        context,
        layer,
        "offsets",
        OFFSET,
        kind="line",
        joins="CROSS JOIN generate_series({first}, {last}) AS i(n)",
        where="i.n <> 0",
        fields={"offset": "{distance}"},
        order="i.n",
        metric=metric_of(context, layer),
        first=0 if side == "left" else -count,
        last=0 if side == "right" else count,
        distance=sql.SQL("(i.n * {})").format(number(spacing)),
        style=sql.Literal(f"quad_segs=8 join={join}"),
    )
