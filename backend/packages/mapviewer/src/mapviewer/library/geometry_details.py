"""Geometry checks and repair: spikes, empty shapes, parts, labels and coordinates."""

from __future__ import annotations

import math

import numpy as np
from psycopg import sql
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError, ProjError

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._shapes import check_type, is_geographic
from mapviewer.library._vertices import Kind, Paths, reshape_vertices, unless_invalid
from mapviewer.library.geometry_checks import (
    LAYER,
    POLYGONS,
    PROBLEMS,
    store_problems,
)
from mapviewer.library.vector_angles_and_counts import angle_at_vertices
from mapviewer.library.vector_grids import Extent
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

LINES_OR_POLYGONS = Port("layer", "vector", help="Line or polygon layer")
ANGLE = Param(
    "angle",
    "number",
    5.0,
    minimum=0,
    maximum=90,
    help="Degrees; the outline turns back more sharply than this",
)


@tools.tool(
    "check_small_angles",
    "Check small angles",
    inputs=[LINES_OR_POLYGONS],
    outputs=[PROBLEMS],
    params=[ANGLE],
)
def check_small_angles(context: RunContext, layer: Vector, angle: float) -> Vector:
    """Find spikes, narrow notches and other places where an outline turns back.

    The result has a point at each such vertex, with the angle between the two segments
    in degrees. ``part``, ``ring`` (polygons only) and ``vertex`` have its position,
    counted from 1. "Remove spikes" removes these vertices.
    """
    check_type(layer, "line", "polygon")
    ws = Workspace.of(context)
    plain = ws.create_vector(
        sql.SQL("SELECT a.fid AS feature_id, a.geom FROM {} AS a").format(
            ws.relation(layer)
        ),
        srid=layer.srid,
    )
    name = f"{layer.name} small angles"
    if not r.count(ws, plain):
        return store_problems(
            ws,
            context,
            sql.SQL("SELECT a.* FROM {} AS a").format(ws.relation(plain)),
            layer.srid,
            name,
        )
    angles = angle_at_vertices.function(context, plain)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT v.feature_id, CASE WHEN v.ring IS NULL THEN 'Line turns back'"
            " WHEN v.angle > 180 THEN 'Narrow notch' ELSE 'Spike' END AS problem,"
            " v.part, v.ring, v.vertex, least(v.angle, 360 - v.angle) AS angle, v.geom"
            " FROM {} AS v WHERE least(v.angle, 360 - v.angle) < {}"
            " ORDER BY v.feature_id, v.part, v.ring, v.vertex"
        ).format(ws.relation(angles), sql.Literal(angle)),
        layer.srid,
        name,
    )


def without_spikes(path: np.ndarray, angle: float, closed: bool) -> np.ndarray:
    """Remove the vertices where a path turns back, again and again until none is left.

    Args:
        path: Vertices in a plane; without the last one if it repeats the first.
        angle: Degrees; sharper turns are removed.
        closed: Whether the path returns to its first vertex.

    Returns:
        Numbers of the vertices that are left.
    """
    kept = np.arange(len(path))
    limit = math.cos(math.radians(angle))
    while len(kept) > 2:
        places = path[kept]
        before, after = np.roll(places, 1, axis=0) - places, np.roll(places, -1, axis=0)
        after = after - places
        sizes = np.hypot(*before.T) * np.hypot(*after.T)
        # Vertices that repeat the one before have no angle, and are not needed.
        repeated = np.hypot(*before.T) == 0
        turns = np.divide(
            (before * after).sum(axis=1),
            sizes,
            out=np.zeros(len(kept)),
            where=sizes > 0,
        )
        sharp = (np.minimum(turns, 1) > limit) & (sizes > 0)
        if not closed:
            sharp[[0, -1]] = repeated[[0, -1]] = False
        if repeated.any():
            kept = kept[~repeated]
            continue
        if not sharp.any():
            break
        # The sharpest one first: without it, others can be good.
        kept = np.delete(kept, int(np.where(sharp, turns, -2).argmax()))
    return kept


@tools.tool(
    "remove_spikes",
    "Remove spikes",
    inputs=[LINES_OR_POLYGONS],
    outputs=[r.RESULT],
    params=[ANGLE],
)
def remove_spikes(context: RunContext, layer: Vector, angle: float) -> Vector:
    """Remove the vertices where an outline goes out and comes back nearly the same way.

    Spikes that point outwards, narrow notches and turns back in lines are removed,
    until no angle is smaller than the limit. All other vertices stay where they are.
    "Check small angles" shows what will be removed. Long, pointed polygons that are
    meant to be so can lose their tip, so choose a small angle.

    Polygons and holes that have nothing else are left out. Features that would become
    invalid are not changed.
    """
    check_type(layer, "line", "polygon")
    degrees = is_geographic(Workspace.of(context), layer.srid)

    def change(kind: Kind, paths: Paths) -> Paths | None:
        if kind == "point":
            return paths
        result = []
        for number, path in enumerate(paths):
            flat = path[:, :2] - path[0, :2]
            if degrees:
                # Angles are right if the meridians are as close together as there.
                flat[:, 0] *= math.cos(math.radians(float(path[:, 1].mean())))
            closed = len(path) > 3 and bool((flat[0] == flat[-1]).all())
            if not closed:
                new = path[without_spikes(flat, angle, closed=False)]
            else:
                kept = without_spikes(flat[:-1], angle, closed=True)
                new = path[np.append(kept, kept[0])]
            if kind == "polygon" and len(new) < 4:
                if number == 0:
                    return None
                continue
            result.append(new)
        return result

    result = reshape_vertices(context, layer, "without spikes", change)
    return unless_invalid(context, layer, result)


# --- polygons and parts


@tools.tool(
    "check_degenerate_polygons",
    "Check degenerate polygons",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
)
def check_degenerate_polygons(context: RunContext, layer: Vector) -> Vector:
    """Find polygons and holes that have no area.

    All their vertices are in line. They cannot be seen on the map, but count as
    features and stop many tools. The result has a point at the first vertex; ``part``
    and ``ring`` have the position of the outline, counted from 1, where ring 1 is the
    outer one.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POLYGONS, what="layer")
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, CASE WHEN h.path[1] = 0"
            " THEN 'Polygon without area' ELSE 'Hole without area' END AS problem,"
            " coalesce(d.path[1], 1) AS part, h.path[1] + 1 AS ring,"
            " ST_StartPoint(l.line) AS geom FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump(ST_CollectionExtract(a.geom, 3)) AS d"
            " CROSS JOIN LATERAL ST_DumpRings(d.geom) AS h"
            " CROSS JOIN LATERAL (SELECT ST_ExteriorRing(h.geom) AS line) AS l"
            # The limit has no unit: it is far below that of any real shape.
            " WHERE ST_Area(ST_Translate(h.geom, -ST_X(ST_StartPoint(l.line)),"
            " -ST_Y(ST_StartPoint(l.line)))) <= 1e-12 * ST_Length(l.line) ^ 2"
            " ORDER BY a.fid, d.path, h.path"
        ).format(ws.relation(layer)),
        layer.srid,
        f"{layer.name} without area",
    )


@tools.tool(
    "check_multipart_features",
    "Check multipart features",
    inputs=[LAYER],
    outputs=[PROBLEMS],
    params=[
        Param(
            "minimum_parts",
            "integer",
            2,
            minimum=2,
            help="Features with fewer parts are not reported",
        )
    ],
)
def check_multipart_features(
    context: RunContext, layer: Vector, minimum_parts: int
) -> Vector:
    """Find features that consist of several parts.

    Two parcels that were joined by mistake look like two features on the map. The
    result has the whole feature and the number of its ``parts``. "Multipart to
    singleparts" makes a feature of each part.
    """
    ws = Workspace.of(context)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, 'Has ' || p.parts || ' parts' AS problem,"
            " p.parts, a.geom FROM {} AS a CROSS JOIN LATERAL"
            " (SELECT count(*)::integer AS parts FROM ST_Dump(a.geom) AS d"
            " WHERE NOT ST_IsEmpty(d.geom)) AS p WHERE p.parts >= {} ORDER BY a.fid"
        ).format(ws.relation(layer), sql.Literal(minimum_parts)),
        layer.srid,
        f"{layer.name} multipart",
    )


@tools.tool(
    "check_polygon_has_one_label_point",
    "Check polygon has one label point",
    inputs=[
        POLYGONS,
        Port("points", "vector", help="Points, one of which belongs to each polygon"),
    ],
    outputs=[PROBLEMS],
)
def check_polygon_has_one_label_point(
    context: RunContext, layer: Vector, points: Vector
) -> Vector:
    """Find polygons with no point in them, or with more than one.

    In drawings, the attributes of an area are often stored in a point inside of it, so
    there has to be exactly one. The result has the polygon and the number of its
    ``points``. A point on a border counts for the polygons on both sides. "Check points
    outside polygons" finds points without a polygon.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    points = r.aligned(ws, context, points, layer.srid, only=r.POINTS, what="points")
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, CASE WHEN n.points = 0 THEN 'No point'"
            " ELSE n.points || ' points' END AS problem, n.points, a.geom"
            " FROM {} AS a CROSS JOIN LATERAL (SELECT count(*)::integer AS points"
            " FROM {} AS o CROSS JOIN LATERAL ST_Dump(o.geom) AS d"
            " WHERE ST_Intersects(o.geom, a.geom) AND ST_Intersects(d.geom, a.geom))"
            " AS n WHERE n.points <> 1 ORDER BY a.fid"
        ).format(ws.relation(layer), ws.relation(points)),
        layer.srid,
        f"{layer.name} labels",
    )


# --- coordinates


def expected_area(srid: int, extent: Extent | None) -> tuple[float, ...]:
    """Return the box in which the coordinates of a layer should be.

    Args:
        srid: Coordinate system of the layer.
        extent: Box in EPSG:3857; the area of use of the system if ``None``.

    Raises:
        ToolError: If there is no such box.
    """
    failed = "The extent cannot be moved to the coordinate system of the layer"
    try:
        crs = CRS.from_epsg(srid)
        area = crs.area_of_use
        source, box = WEB_SRID, extent
        if box is None:
            if area is None:
                raise ToolError(
                    "It is not known where this coordinate system is used; choose an"
                    " extent"
                )
            source = 4326
            # Systems that cross the date line have a west that is east of their east.
            east = area.east + (360 if area.east < area.west else 0)
            box = (area.west, area.south, east, area.north)
        if source == srid:
            return tuple(box)
        mover = Transformer.from_crs(source, srid, always_xy=True)
        found = mover.transform_bounds(*box, densify_pts=50)
    except (CRSError, ProjError):
        raise ToolError(failed) from None
    if not all(map(math.isfinite, found)):
        raise ToolError(failed)
    return found


@tools.tool(
    "check_coordinates_in_range",
    "Check coordinates in range",
    inputs=[LAYER],
    outputs=[PROBLEMS],
    params=[
        Param(
            "extent",
            "extent",
            None,
            help="West, south, east and north in EPSG:3857, the system of the map."
            " Empty: the area for which the layer's coordinate system is made",
        )
    ],
)
def check_coordinates_in_range(
    context: RunContext, layer: Vector, extent: Extent | None
) -> Vector:
    """Find features with coordinates outside of the area where they should be.

    Typical reasons are swapped or missing digits, X and Y the wrong way round, or a
    coordinate system that does not belong to the layer. If nearly all features are
    found, look at the coordinate system first.

    The result has the whole features. ``x_minimum``, ``y_minimum``, ``x_maximum`` and
    ``y_maximum`` are their coordinates, and the log has the area that was expected.
    """
    ws = Workspace.of(context)
    box = expected_area(layer.srid, extent)
    if box[0] > box[2]:
        box = (-math.inf, box[1], math.inf, box[3])
    context.log(f"Expected: {', '.join(f'{value:,.6g}' for value in box)}")
    sides = [sql.Literal(float(value)) for value in box]
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT a.fid AS feature_id, concat_ws(' and ',"
            " CASE WHEN ST_XMin(a.geom) < {west} THEN 'too far west' END,"
            " CASE WHEN ST_XMax(a.geom) > {east} THEN 'too far east' END,"
            " CASE WHEN ST_YMin(a.geom) < {south} THEN 'too far south' END,"
            " CASE WHEN ST_YMax(a.geom) > {north} THEN 'too far north' END) AS problem,"
            " ST_XMin(a.geom) AS x_minimum, ST_YMin(a.geom) AS y_minimum,"
            " ST_XMax(a.geom) AS x_maximum, ST_YMax(a.geom) AS y_maximum, a.geom"
            " FROM {layer} AS a WHERE ST_XMin(a.geom) < {west}"
            " OR ST_XMax(a.geom) > {east} OR ST_YMin(a.geom) < {south}"
            " OR ST_YMax(a.geom) > {north} ORDER BY a.fid"
        ).format(
            west=sides[0],
            south=sides[1],
            east=sides[2],
            north=sides[3],
            layer=ws.relation(layer),
        ),
        layer.srid,
        f"{layer.name} out of range",
    )
