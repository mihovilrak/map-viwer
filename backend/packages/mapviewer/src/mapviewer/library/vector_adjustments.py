"""Vector geometry: right angles, curves through points, longitudes and coordinates."""

from __future__ import annotations

from typing import LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._relations import fetch
from mapviewer.library._shapes import (
    LAYER,
    POINTS,
    RESULT,
    Kind,
    added_fields,
    check_amount,
    check_type,
    is_geographic,
    is_metric,
    metric_of,
    moved_point,
    number,
    reshape,
    total,
    transformed,
)
from mapviewer.library._vertices import Paths, reshape_vertices
from mapviewer.library.vector_lines import points_to_path
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


@tools.tool("bounding_diagonal", "Bounding diagonal", inputs=[LAYER], outputs=[RESULT])
def bounding_diagonal(context: RunContext, layer: Vector) -> Vector:
    """Draw the diagonal of the bounding box of each feature.

    The line runs from the lowest to the highest coordinates, with heights if the layer
    has them, so its direction and length show the size of a feature. Single points have
    no diagonal and are left out.
    """
    return reshape(
        context,
        layer,
        "diagonals",
        "CASE WHEN ST_3DLength(d.geom) > 0 THEN d.geom END",
        joins="CROSS JOIN LATERAL (SELECT ST_BoundingDiagonal({g}) AS geom) AS d",
    )


@tools.tool(
    "densify_by_count",
    "Densify by count",
    inputs=[Port("layer", "vector", help="Line or polygon layer")],
    outputs=[RESULT],
    params=[
        Param(
            "count",
            "integer",
            1,
            minimum=1,
            maximum=10_000,
            help="Number of vertices to add to every segment",
        )
    ],
)
def densify_by_count(context: RunContext, layer: Vector, count: int) -> Vector:
    """Add the same number of vertices to every segment, evenly spaced.

    The shape stays the same. Heights and measures of the new vertices lie between those
    of their neighbours. "Densify by interval" adds more vertices to longer segments.
    """
    check_type(layer, "line", "polygon")
    check_amount(
        total(Workspace.of(context), layer, layer.srid, "ST_NPoints({g})")
        * (count + 1.0),
        "vertices",
    )
    shares = np.arange(count + 1)[None, :, None] / (count + 1)

    def change(kind: Kind, paths: Paths) -> Paths:
        if kind == "point":
            return paths
        result = []
        for path in paths:
            steps = path[:-1, None] + (path[1:] - path[:-1])[:, None] * shares
            steps = steps.reshape(-1, path.shape[1])
            result.append(np.concatenate([steps, path[-1:]]))
        return result

    return reshape_vertices(context, layer, "densified", change)


@tools.tool(
    "quantize_coordinates",
    "Quantize coordinates",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "digits",
            "integer",
            minimum=-10,
            maximum=15,
            help="Digits after the point that matter: 2 is centimetres in a layer in"
            " metres, 7 about a centimetre in degrees; -1 is tens",
        )
    ],
)
def quantize_coordinates(context: RunContext, layer: Vector, digits: int) -> Vector:
    """Remove digits that mean nothing, so that the layer needs less space.

    Every coordinate moves by less than the last digit that matters. Different from
    "Reduce precision", the numbers are not round afterwards, but they can be compressed
    well. Shapes with details smaller than that can become invalid.
    """
    return reshape(
        context,
        layer,
        "quantized",
        "ST_QuantizeCoordinates({g}, {digits})",
        digits=sql.Literal(digits),
    )


# --- longitudes


@tools.tool(
    "shift_longitude",
    "Shift longitude",
    inputs=[Port("layer", "vector", help="Layer in degrees")],
    outputs=[RESULT],
    params=[
        Param(
            "to",
            "choice",
            "0 to 360",
            choices=("0 to 360", "-180 to 180"),
            help="Longitudes of the result",
        )
    ],
)
def shift_longitude(context: RunContext, layer: Vector, to: str) -> Vector:
    """Move longitudes between the ranges -180 to 180 and 0 to 360 degrees.

    With 0 to 360, features on both sides of the date line lie next to each other. A
    feature with a segment that is more than 180 degrees long is taken for one that
    crosses the border of its old range, and becomes whole. Features that cross the
    border of the new range are cut there.
    """
    if not is_geographic(Workspace.of(context), layer.srid):
        raise ToolError("The layer is not in degrees")
    outside = total(
        Workspace.of(context),
        layer,
        layer.srid,
        "(ST_XMin({g}) < -180 OR ST_XMax({g}) > 360)::integer",
    )
    if outside:
        raise ToolError("The layer has longitudes below -180 or above 360")
    cut, move = (0.0, 360.0) if to == "0 to 360" else (180.0, -360.0)
    test: LiteralString = "ST_XMin({g}) >= 0"
    if to != "0 to 360":
        test = "ST_XMax({g}) <= 180"
    return reshape(
        context,
        layer,
        to,
        # Parts from both sides of the border can touch afterwards.
        "CASE WHEN " + test + " THEN {g} WHEN j.jumps THEN ST_ShiftLongitude({g})"
        " WHEN ST_IsValid(w.geom) OR NOT ST_IsValid({g}) THEN w.geom"
        " ELSE ST_UnaryUnion(w.geom) END",
        joins="CROSS JOIN LATERAL"
        " (SELECT coalesce(max(ST_XMax(s.geom) - ST_XMin(s.geom)), 0) > 180"
        " AND ST_XMax({g}) - ST_XMin({g}) < 360 AS jumps FROM ST_Dump({g}) AS d"
        " CROSS JOIN LATERAL ST_DumpSegments("
        "CASE WHEN ST_Dimension(d.geom) > 0 THEN d.geom END) AS s) AS j"
        " CROSS JOIN LATERAL (SELECT ST_CollectionHomogenize("
        "ST_WrapX({g}, {cut}, {move})) AS geom) AS w",
        cut=cut,
        move=move,
    )


@tools.tool(
    "wrap_around_x",
    "Wrap around X",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("x", "number", help="Where to cut, in the units of the layer"),
        Param(
            "move",
            "number",
            help="Added to the X of what lies on one side: on the left if it is"
            " positive, on the right if it is negative",
        ),
    ],
)
def wrap_around_x(context: RunContext, layer: Vector, x: float, move: float) -> Vector:
    """Cut features at a vertical line and move all that is on one side of it.

    For example, a world map in degrees with the Pacific in its middle: x -30 and move
    360. Features that cross the line get several parts.
    """
    if move == 0:
        raise ToolError("move: must not be 0")
    return reshape(
        context,
        layer,
        "wrapped",
        # The parts of a feature with several parts would be collections in collections.
        "ST_CollectionHomogenize(ST_WrapX({g}, {x}, {move}))",
        x=x,
        move=move,
    )


# --- points at the same place


@tools.tool(
    "points_displacement",
    "Points displacement",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "radius",
            "number",
            10.0,
            minimum=0.001,
            help="Metres from the common place to the moved points",
        ),
        Param(
            "tolerance",
            "number",
            0.0,
            minimum=0,
            help="Metres; points that are this close to each other count as being at"
            " the same place",
        ),
        Param(
            "first_angle",
            "number",
            0.0,
            minimum=0,
            maximum=360,
            help="Direction of the first point, in degrees clockwise from north",
        ),
    ],
)
def points_displacement(
    context: RunContext,
    layer: Vector,
    radius: float,
    tolerance: float,
    first_angle: float,
) -> Vector:
    """Spread points that lie on top of each other evenly on a circle.

    The circle is around their common place, the mean if they are not at exactly the
    same one. A chain of points that are each close to the next is one place. Other
    points stay where they are. The field ``overlapping`` has the number
    of points at the place, and ``moved`` the distance in metres. Points with several
    parts are treated as one point at their centre.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    planar = is_metric(ws, layer.srid)
    centre = sql.SQL("ST_SetSRID(ST_MakePoint(g.x, g.y), {})").format(
        sql.Literal(metric)
    )
    place = moved_point(
        planar,
        layer.srid,
        transformed(centre, metric, layer.srid),
        number(radius),
        sql.SQL("({} + 360.0 * (g.place - 1) / g.many)").format(number(first_angle)),
    )
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "WITH points AS (SELECT a.fid, ST_Centroid({geom}) AS geom"
            " FROM {layer} AS a WHERE ST_Dimension(a.geom) = 0"
            " AND NOT ST_IsEmpty(a.geom)),"
            " grouped AS (SELECT p.fid, p.geom,"
            " ST_ClusterWithinWin(p.geom, {tolerance}) OVER (ORDER BY p.fid ROWS"
            " BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS cluster"
            " FROM points AS p),"
            " counted AS (SELECT s.fid, row_number() OVER"
            " (PARTITION BY s.cluster ORDER BY s.fid) AS place,"
            " count(*) OVER (PARTITION BY s.cluster) AS many,"
            " avg(ST_X(s.geom)) OVER (PARTITION BY s.cluster) AS x,"
            " avg(ST_Y(s.geom)) OVER (PARTITION BY s.cluster) AS y, s.geom"
            " FROM grouped AS s)"
            " SELECT a.fid, CASE WHEN g.many > 1 THEN {place} ELSE a.geom END AS geom"
            " {attributes} {fields} FROM {layer} AS a JOIN counted AS g"
            " ON g.fid = a.fid"
        ).format(
            geom=transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            layer=ws.relation(layer),
            tolerance=number(tolerance),
            place=place,
            attributes=attributes,
            fields=added_fields(
                names,
                {
                    "overlapping": "g.many::integer",
                    "moved": "CASE WHEN g.many > 1"
                    " THEN ST_Distance({new}, g.geom) ELSE 0 END",
                },
                {"new": transformed(place, layer.srid, metric)},
            ),
        ),
        srid=layer.srid,
        name=f"{layer.name} spread",
        context=context,
    )


# --- curves


def catmull_rom(path: np.ndarray, segments: int) -> np.ndarray:
    """Return a smooth curve through all vertices of a path.

    This is the centripetal Catmull-Rom spline, which has no loops and does not swing
    out far between vertices that are close together.

    Args:
        path: The vertices, in two dimensions or more; closed if the last one is at the
            same place as the first.
        segments: Pieces between two vertices.
    """
    steps = np.hypot(*(path[1:, :2] - path[:-1, :2]).T)
    path = path[np.concatenate([[True], steps > 0])]
    if len(path) < 3:
        return path
    if len(path) > 3 and (path[0, :2] == path[-1, :2]).all():
        points = np.concatenate([path[-2:-1], path, path[1:2]])
    else:
        before, after = 2 * path[0] - path[1], 2 * path[-1] - path[-2]
        points = np.concatenate([before[None], path, after[None]])
    knots = np.sqrt(np.hypot(*(points[1:, :2] - points[:-1, :2]).T))
    knots = np.concatenate([[0], np.cumsum(knots)])
    p0, p1, p2, p3 = (points[i : len(points) - 3 + i, None] for i in range(4))
    t0, t1, t2, t3 = (knots[i : len(knots) - 3 + i, None, None] for i in range(4))
    t = t1 + (t2 - t1) * np.arange(segments)[None, :, None] / segments
    a1 = ((t1 - t) * p0 + (t - t0) * p1) / (t1 - t0)
    a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
    a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
    b1 = ((t2 - t) * a1 + (t - t0) * a2) / (t2 - t0)
    b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
    curve = ((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1)
    curve[:, 0] = path[:-1]
    return np.concatenate([curve.reshape(-1, path.shape[1]), path[-1:]])


@tools.tool(
    "curve_through_points",
    "Curve through points",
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
        Param(
            "segments",
            "integer",
            10,
            minimum=2,
            maximum=100,
            help="Straight pieces between two points; more give a rounder line",
        ),
    ],
)
def curve_through_points(
    context: RunContext,
    layer: Vector,
    order_field: str | None,
    group_field: str | None,
    close: bool,
    segments: int,
) -> Vector:
    """Draw a smooth line through points, in the order of a field.

    The line goes through every point. Two points are connected by a straight line, and
    groups with only one point are left out. The field ``points`` has the number of
    points. "Points to path" connects points with straight lines.
    """
    amount = total(Workspace.of(context), layer, layer.srid, "ST_NPoints({g})")
    check_amount(amount * segments, "vertices")
    path = points_to_path.function(context, layer, order_field, group_field, close)

    def change(_kind: Kind, paths: Paths) -> Paths:
        return [catmull_rom(path, segments) for path in paths]

    return reshape_vertices(context, path, "smoothed", change, metric=True)


# --- right angles


def _groups(count: int, pairs: np.ndarray) -> np.ndarray:
    """Return a number for each vertex, the same for all that are connected."""
    parent = np.arange(count)

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for one, other in pairs:
        parent[root(one)] = root(other)
    return np.array([root(i) for i in range(count)])


def _main_direction(path: np.ndarray, tolerance: float) -> float:
    """Return the direction, from 0 to 90 degrees, that suits most of the length."""
    steps = path[1:, :2] - path[:-1, :2]
    lengths = np.hypot(*steps.T)
    angles = np.degrees(np.arctan2(steps[:, 1], steps[:, 0])) % 90
    candidates = angles[np.argsort(-lengths, kind="stable")[:500]]
    away = (angles[None] - candidates[:, None] + 45) % 90 - 45
    fits = np.abs(away) <= tolerance
    best = int(np.argmax((fits * lengths).sum(axis=1)))
    weights = fits[best] * lengths
    return float(candidates[best] + (away[best] * weights).sum() / weights.sum())


def right_angles(paths: Paths, tolerance: float) -> Paths:
    """Turn the segments of a part that are nearly parallel or at right angles.

    Connected segments that run along the main direction get the same place across it.
    That is the mean of their vertices, which is how the vertices move least.

    Args:
        paths: Outer ring or line, and holes, which follow its direction.
        tolerance: Degrees by which a segment may be off; less than 45.
    """
    outer = paths[0]
    if not (outer[0, :2] != outer[:, :2]).any():
        return paths
    angle = np.radians(_main_direction(outer, tolerance))
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    middle = outer[:, :2].mean(axis=0)
    limit = np.tan(np.radians(tolerance)) * (1 + 1e-9)
    result = []
    for path in paths:
        closed = len(path) > 2 and bool((path[0, :2] == path[-1, :2]).all())
        count = len(path) - closed
        flat = (path[:count, :2] - middle) @ turn
        pairs = np.stack([np.arange(count), np.arange(1, count + 1)], axis=1)
        pairs = pairs % count if closed else pairs[:-1]
        sizes = np.abs(flat[pairs[:, 1]] - flat[pairs[:, 0]])
        for across in (0, 1):
            straight = (sizes[:, across] <= limit * sizes[:, 1 - across]) & (
                sizes[:, 1 - across] > 0
            )
            _, group = np.unique(_groups(count, pairs[straight]), return_inverse=True)
            means = np.bincount(group, flat[:, across]) / np.bincount(group)
            flat[:, across] = means[group]
        new = path.copy()
        new[:count, :2] = flat @ turn.T + middle
        if closed:
            new[-1, :2] = new[0, :2]
        result.append(new)
    return result


@tools.tool(
    "orthogonalize",
    "Orthogonalize",
    inputs=[Port("layer", "vector", help="Polygon or line layer, such as buildings")],
    outputs=[RESULT],
    params=[
        Param(
            "tolerance",
            "number",
            15.0,
            minimum=0.1,
            maximum=40,
            help="Degrees; segments that are off by more keep their direction",
        )
    ],
)
def orthogonalize(context: RunContext, layer: Vector, tolerance: float) -> Vector:
    """Make angles that are nearly right exactly right, for example of buildings.

    Every part of a feature has a main direction, that of most of its outline. Segments
    that are nearly parallel to it or at a right angle to it become exactly so, and the
    vertices move as little as possible. Angles that are nearly straight become
    straight. Features that would become invalid are not changed.

    Features are treated one by one, so gaps and overlaps can appear between
    neighbours. Round shapes get corners.
    """
    check_type(layer, "line", "polygon")

    def change(kind: Kind, paths: Paths) -> Paths:
        return paths if kind == "point" else right_angles(paths, tolerance)

    ws = Workspace.of(context)
    changed = reshape_vertices(context, layer, "orthogonal", change, metric=True)
    join = sql.SQL("{} AS b JOIN {} AS a ON a.fid = b.fid").format(
        ws.relation(layer), ws.relation(changed)
    )
    broken = sql.SQL("(ST_IsValid(b.geom) AND NOT ST_IsValid(a.geom))")
    [(count,)] = fetch(
        ws, sql.SQL("SELECT count(*) FROM {} WHERE {}").format(join, broken)
    )
    if not count:
        return changed
    context.log(f"{count} features would become invalid and were not changed")
    attributes, _ = ws.attributes(changed, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, CASE WHEN {} THEN b.geom ELSE a.geom END AS geom {} FROM {}"
        ).format(broken, attributes, join),
        srid=layer.srid,
        name=changed.name,
        context=context,
    )
