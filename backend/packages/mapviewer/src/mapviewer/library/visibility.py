"""Visibility between points, over terrain and between buildings."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pyproj
from psycopg import sql
from rasterio.crs import CRS

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._raster import (
    BAND,
    Points,
    Track,
    layer_crs,
    move_points,
    open_raster,
    read_points,
    store_shapes,
)
from mapviewer.library._raster_math import Cells, visible
from mapviewer.library._shapes import metric_of, transformed
from mapviewer.library.raster_conversion import cell_metres
from mapviewer.library.terrain import EYE, HEIGHTS, TARGET
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

MOST_PAIRS = 20_000
_EARTH = CRS.from_epsg(4326)


# --- over terrain


@tools.tool(
    "intervisibility",
    "Intervisibility",
    inputs=[
        Port("points", "vector", help="Points from which to look"),
        Port(
            "targets",
            "vector",
            help="Points to look at; the same layer finds which of its points see each"
            " other",
        ),
        HEIGHTS,
    ],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        EYE,
        TARGET,
        Param(
            "maximum_distance",
            "number",
            10_000,
            minimum=1,
            maximum=1e8,
            help="Leave out pairs that are farther apart, in metres",
        ),
        Param(
            "curvature",
            "boolean",
            True,
            help="Include the curvature of the earth and normal refraction of light",
        ),
        Param(
            "only_visible",
            "boolean",
            False,
            help="Leave out the lines between points that do not see each other",
        ),
    ],
)
def intervisibility(
    context: RunContext,
    points: Vector,
    targets: Vector,
    heights: Raster,
    band: int,
    observer_height: float,
    target_height: float,
    maximum_distance: float,
    curvature: bool,
    only_visible: bool,
) -> Vector:
    """Find out which points see each other over the terrain.

    The result has a straight line from every point to every target within the distance,
    with these fields:

    - ``from_point`` and ``to_point``: ids of both
    - ``visible``: whether the target can be seen
    - ``distance``: in metres
    - ``too_low``: how many metres higher the target would have to be to be seen; 0 if
      it is visible

    Heights must be in metres and are interpolated between cells. Use a surface model
    if trees and buildings should block the view. Pairs with parts of the line outside
    of the heights are left out. At most 20,000 pairs; "Viewshed" finds everything that
    can be seen from a few points.
    """
    ws = Workspace.of(context)
    crs = layer_crs(points)
    near = read_points(ws, context, points, crs)
    far = read_points(ws, context, targets, crs)
    same = points.table == targets.table
    with open_raster(heights) as reader:
        reader.check_band(band)
        step = cell_metres(reader)
        rows: list[tuple[Any, ...]] = []
        unknown = 0
        pairs = _pairs(near, far, crs, maximum_distance, same)
        for number, (start, end, length) in enumerate(pairs):
            if number % 50 == 0:
                context.progress(0.9 * number / len(pairs))
            track = _straight(near, start, far, end, crs, length, step)
            track = track.through(reader.grid)
            ground = reader.at(band, *track.in_crs(reader.grid.crs), smooth=True)
            if np.isnan(ground).any():
                unknown += 1
                continue
            seen = bool(
                visible(
                    track.distance, ground, observer_height, target_height, curvature
                )[-1]
            )
            if only_visible and not seen:
                continue
            missing = _too_low(
                track.distance, ground, observer_height, target_height, curvature
            )
            rows.append(
                (
                    {
                        "type": "LineString",
                        "coordinates": [
                            [float(near.xs[start]), float(near.ys[start])],
                            [float(far.xs[end]), float(far.ys[end])],
                        ],
                    },
                    near.fids[start],
                    far.fids[end],
                    seen,
                    length,
                    0.0 if seen else missing,
                )
            )
    if unknown:
        context.log(
            f"{unknown} pairs were left out, because their line has parts without"
            " heights",
            "warning",
        )
    if not rows:
        raise ToolError(
            "No points see each other"
            if only_visible and unknown < len(pairs)
            else "No pair of points has heights in between"
        )
    context.log(f"{sum(row[3] for row in rows):,} of {len(pairs):,} pairs are visible")
    return store_shapes(
        ws,
        context,
        crs,
        [
            ("from_point", "integer"),
            ("to_point", "integer"),
            ("visible", "boolean"),
            ("distance", "double precision"),
            ("too_low", "double precision"),
        ],
        rows,
        name=f"{points.name or 'Points'} intervisibility",
    )


def _pairs(
    near: Points, far: Points, crs: CRS, limit: float, same: bool
) -> list[tuple[int, int, float]]:
    """Return places of points and targets within a distance, and the metres."""
    if len(near.fids) * len(far.fids) > 25_000_000:
        raise ToolError("There are too many points; select some of them")
    lon, lat = move_points(crs, _EARTH, near.xs, near.ys)
    lon2, lat2 = move_points(crs, _EARTH, far.xs, far.ys)
    geod = pyproj.Geod(ellps="WGS84")
    found: list[tuple[int, int, float]] = []
    for start in range(len(near.fids)):
        size = len(far.fids)
        _, _, length = geod.inv(
            np.full(size, lon[start]), np.full(size, lat[start]), lon2, lat2
        )
        for end in np.flatnonzero((length > 1e-6) & (length <= limit)).tolist():
            if not (same and near.fids[start] == far.fids[end]):
                found.append((start, end, float(length[end])))
        if len(found) > MOST_PAIRS:
            raise ToolError(
                f"There are more than {MOST_PAIRS:,} pairs of points; choose a shorter"
                " distance or select fewer points"
            )
    if not found:
        raise ToolError("There are no two points within the distance")
    return found


def _straight(
    near: Points,
    start: int,
    far: Points,
    end: int,
    crs: CRS,
    length: float,
    step: float,
) -> Track:
    """Return points along the line between two points."""
    count = max(1, math.ceil(length / step - 0.01))
    if count > 100_000:
        raise ToolError(
            "The points are too far apart for the cells of the raster; choose a shorter"
            " distance"
        )
    share = np.arange(count + 1) / count
    xs = near.xs[start] + (far.xs[end] - near.xs[start]) * share
    ys = near.ys[start] + (far.ys[end] - near.ys[start]) * share
    return Track(near.fids[start], crs, xs, ys, share * length)


def _too_low(
    distance: Cells, ground: Cells, eye: float, target: float, curved: bool
) -> float:
    """Return how much higher the end of a profile has to be to be seen."""
    if curved:
        ground = ground - (1 - 0.13) * distance**2 / (2 * 6_371_000.0)
    start = ground[0] + eye
    if len(ground) < 3:
        return 0.0
    steepest = ((ground[1:-1] - start) / distance[1:-1]).max()
    needed = start + steepest * distance[-1]
    return max(0.0, float(needed - ground[-1] - target))


# --- between buildings

_MOST_WALLS = 20_000


@tools.tool(
    "visible_area_in_2d",
    "Visible area in 2D",
    inputs=[
        Port("points", "vector", help="Up to 1,000 points from which to look"),
        Port(
            "obstacles",
            "vector",
            help="Polygons such as buildings, or lines such as walls, that block the"
            " view",
        ),
    ],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "maximum_distance",
            "number",
            500,
            minimum=0.01,
            maximum=1e6,
            help="How far to look, in metres",
        )
    ],
)
def visible_area_in_2d(
    context: RunContext, points: Vector, obstacles: Vector, maximum_distance: float
) -> Vector:
    """Find the area that can be seen from each point between buildings and walls.

    Obstacles block the view whatever their height is: the ground is seen as a flat
    plan. The outlines of polygons are the walls, so a point inside a building sees the
    inside of it. From a point exactly on a wall, both sides can be seen.

    The result has a polygon for each point, with the fields of the point, the true
    ``visible_area`` in square metres and ``visible_percent``, its share of the circle
    with the maximum distance. Circles have 128 corners. A point can have at most 20,000
    walls around it.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, points)
    [(amount,)] = r.fetch(
        ws,
        sql.SQL("SELECT count(*) FROM {} AS t WHERE NOT ST_IsEmpty(t.geom)").format(
            ws.relation(points)
        ),
    )
    if amount > 1000:
        raise ToolError(f"{amount:,} points are too many; select up to 1,000")
    where = read_points(ws, context, points, CRS.from_epsg(metric))
    other = r.aligned(ws, context, obstacles, metric, valid=True)
    whole = 64 * math.sin(math.tau / 128) * maximum_distance**2

    def rows() -> Iterator[tuple[Any, ...]]:
        for number, fid in enumerate(where.fids):
            context.progress(0.9 * number / len(where.fids))
            x, y = float(where.xs[number]), float(where.ys[number])
            walls = _walls(ws, other, metric, x, y, maximum_distance)
            ring = visible_ring(walls, context)
            area = _area(ring)
            ring = [(x + dx, y + dy) for dx, dy in [*ring, ring[0]]]
            yield (
                {"type": "Polygon", "coordinates": [ring]},
                fid,
                area,
                min(100.0, 100 * area / whole),
            )

    shapes = store_shapes(
        ws,
        context,
        CRS.from_epsg(metric),
        [
            ("source", "integer"),
            ("area", "double precision"),
            ("percent", "double precision"),
        ],
        rows(),
        name="shapes",
        shape="ST_CollectionExtract(ST_MakeValid({}), 3)",
    )
    attributes, names = ws.attributes(points, "a")
    added = r.new_columns(
        {
            "visible_area": sql.SQL("s.area"),
            "visible_percent": sql.SQL("s.percent"),
        },
        names,
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {} {} FROM {} AS a JOIN {} AS s"
            " ON s.source = a.fid"
        ).format(
            transformed(sql.SQL("s.geom"), metric, points.srid),
            attributes,
            added,
            ws.relation(points),
            ws.relation(shapes),
        ),
        srid=points.srid,
        name=f"{points.name or 'Points'} visible area",
        context=context,
    )


def _walls(
    ws: Workspace, obstacles: Vector, srid: int, x: float, y: float, distance: float
) -> Cells:
    """Return the walls around a point, and the circle, as segments.

    They only touch at their ends.

    Returns:
        x and y of the start and end of each, seen from the point.
    """
    rows = r.fetch(
        ws,
        sql.SQL(
            "WITH area AS (SELECT ST_Buffer(ST_SetSRID(ST_MakePoint({x}, {y}), {srid}),"
            " {distance}, 32) AS circle), walls AS (SELECT ST_Intersection("
            "CASE WHEN ST_Dimension(o.geom) = 2"
            " THEN ST_Boundary(ST_Force2D(o.geom))"
            " ELSE ST_Force2D(o.geom) END, area.circle) AS geom"
            " FROM {obstacles} AS o, area"
            " WHERE ST_Dimension(o.geom) > 0 AND ST_Intersects(o.geom, area.circle)"
            " UNION ALL SELECT ST_Boundary(area.circle) FROM area),"
            " whole AS (SELECT ST_UnaryUnion(ST_CollectionExtract("
            "ST_Collect(w.geom), 2)) AS geom FROM walls AS w WHERE"
            " NOT ST_IsEmpty(w.geom))"
            " SELECT ST_XMin(s.a) - {x}, ST_YMin(s.a) - {y}, ST_XMin(s.b) - {x},"
            " ST_YMin(s.b) - {y} FROM (SELECT ST_StartPoint(d.geom) AS a,"
            " ST_EndPoint(d.geom) AS b FROM whole,"
            " LATERAL ST_DumpSegments(whole.geom) AS d LIMIT {most}) AS s"
        ).format(
            x=sql.Literal(x),
            y=sql.Literal(y),
            srid=sql.Literal(srid),
            distance=sql.Literal(distance),
            obstacles=ws.relation(obstacles),
            most=sql.Literal(_MOST_WALLS + 1),
        ),
    )
    if len(rows) > _MOST_WALLS:
        raise ToolError(
            f"There are more than {_MOST_WALLS:,} walls around a point; choose a"
            " shorter distance or simplify the obstacles"
        )
    return np.array(rows, float).reshape(-1, 4)


def _cross(ax: Cells, ay: Cells, bx: Cells, by: Cells) -> Cells:
    return ax * by - ay * bx


def visible_ring(walls: Cells, context: RunContext) -> list[tuple[float, float]]:
    """Return the corners of the area that can be seen from 0, 0.

    Between the directions of two neighbouring corners of the walls, the nearest wall is
    always the same one.

    Args:
        walls: Segments that only touch at their ends, and that enclose the place.
        context: Stops the work if the run is cancelled.
    """
    ax, ay, bx, by = walls.T
    along_x, along_y = bx - ax, by - ay
    offset = _cross(ax, ay, along_x, along_y)
    angles = np.unique(
        np.concatenate([np.arctan2(ay, ax), np.arctan2(by, bx)]) % math.tau
    )
    ends = np.append(angles[1:], angles[0] + math.tau)
    wide = ends - angles > 1e-12
    angles, ends = angles[wide], ends[wide]
    ring: list[tuple[float, float]] = []
    chunk = max(1, 4_000_000 // len(walls))
    tiny = 1e-9 * float(np.abs(walls).max())
    for first in range(0, len(angles), chunk):
        context.check_cancelled()
        low, high = angles[first : first + chunk], ends[first : first + chunk]
        middle = (low + high) / 2
        ux, uy = np.cos(middle)[:, None], np.sin(middle)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            turn = _cross(ux, uy, along_x, along_y)
            away = offset / turn
            share = _cross(ax, ay, ux, uy) / turn
        hit = (away > tiny) & (share >= 0) & (share <= 1)
        away = np.where(hit, away, np.inf)
        nearest = away.argmin(axis=1)
        for place in np.flatnonzero(np.isfinite(away.min(axis=1))).tolist():
            wall = nearest[place]
            for angle in (float(low[place]), float(high[place])):
                x, y = math.cos(angle), math.sin(angle)
                turned = float(x * along_y[wall] - y * along_x[wall])
                if turned:
                    length = float(offset[wall]) / turned
                    _add(ring, (x * length, y * length), tiny)
    return ring


def _add(
    ring: list[tuple[float, float]], corner: tuple[float, float], tiny: float
) -> None:
    """Add a corner, unless it is the last one again."""
    if not ring or math.dist(ring[-1], corner) > tiny:
        ring.append(corner)


def _area(ring: list[tuple[float, float]]) -> float:
    xs, ys = np.array(ring).T
    return float(abs(xs @ np.roll(ys, -1) - ys @ np.roll(xs, -1)) / 2)
