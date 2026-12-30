"""3D: distances, positions and directions in space."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library import _solids as solids
from mapviewer.library._raster import BAND, add_fields, open_raster, stage
from mapviewer.library._shapes import (
    LAYER,
    LINES,
    RESULT,
    in_system,
    metric_of,
    reshape,
    transformed,
)
from mapviewer.library._solids import Body, Points
from mapviewer.library.raster_statistics import TOUCHED, _polygons, _progress, _Small
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

NEAR = Port("near", "vector", help="Layer to measure to; can be the same one")
_MOST_ROWS = 1_000_000
_MOST_PAIRS = 20_000_000


def _has_heights(ws: Workspace, layer: Vector) -> bool:
    [(found,)] = r.fetch(
        ws,
        sql.SQL(
            "SELECT EXISTS (SELECT 1 FROM {} AS t WHERE ST_CoordDim(t.geom) > 2"
            " AND NOT ST_HasM(t.geom) OR ST_CoordDim(t.geom) = 4)"
        ).format(ws.relation(layer)),
    )
    return found


def _in_metres(
    context: RunContext, layer: Vector, near: Vector
) -> tuple[Vector, Vector, sql.Composable]:
    """Return both layers in the same system in metres, and what keeps pairs apart."""
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    for data in (layer, near):
        if not _has_heights(ws, data):
            context.log(
                f"{r.label(data, 'A layer')} has no heights; its features are at 0",
                "warning",
            )
    same: sql.Composable = sql.SQL("true")
    if layer.table == near.table:
        same = sql.SQL("a.fid <> o.fid")
    return in_system(ws, layer, metric), in_system(ws, near, metric), same


_A, _O = sql.SQL("ST_Force3DZ(a.geom)"), sql.SQL("ST_Force3DZ(o.geom)")
_BOTH = sql.SQL("NOT ST_IsEmpty(a.geom) AND NOT ST_IsEmpty(o.geom)")


def _within(distance: float) -> sql.Composable:
    """Return the condition that a pair is close enough; the first part has an index."""
    return sql.SQL(
        "a.geom && ST_Expand(o.geom, {0}) AND ST_3DDWithin({1}, {2}, {0})"
    ).format(sql.Literal(distance), _A, _O)


def _check_pairs(ws: Workspace, layer: Vector, near: Vector) -> None:
    if r.count(ws, layer) * r.count(ws, near) > _MOST_PAIRS:
        raise ToolError(
            "There are too many pairs of features; choose a maximum distance or select"
            " fewer features"
        )


MAXIMUM = Param(
    "maximum_distance",
    "number",
    None,
    minimum=0,
    maximum=1e9,
    help="Leave out pairs that are farther apart, in metres; empty for no limit",
)


# --- pairs


@tools.tool(
    "3d_distance",
    "3D distance",
    inputs=[LAYER, NEAR],
    outputs=[Port("result", "table")],
    params=[MAXIMUM],
)
def distance_in_space(
    context: RunContext, layer: Vector, near: Vector, maximum_distance: float | None
) -> Table:
    """List the distances between features in space, heights included.

    The table has the ids of both features, ``distance`` in space between their closest
    points, and ``flat_distance`` on the map, both in metres. If both inputs are the
    same layer, each pair is listed in both directions.

    Heights must be in metres. Features without heights are at 0. The surface of a solid
    counts, not its inside. At most 1 million pairs; use a maximum distance for large
    layers.
    """
    ws = Workspace.of(context)
    one, other, same = _in_metres(context, layer, near)
    if maximum_distance is None:
        _check_pairs(ws, one, other)
    close = sql.SQL("true") if maximum_distance is None else _within(maximum_distance)
    result = ws.create_table(
        sql.SQL(
            "SELECT a.fid AS feature_id, o.fid AS near_id,"
            " ST_3DDistance({}, {}) AS distance,"
            " ST_Distance(a.geom, o.geom) AS flat_distance"
            " FROM {} AS a JOIN {} AS o ON {} AND {} AND {}"
            " ORDER BY 1, 2 LIMIT {}"
        ).format(
            _A,
            _O,
            ws.relation(one),
            ws.relation(other),
            same,
            _BOTH,
            close,
            sql.Literal(_MOST_ROWS + 1),
        ),
        name=f"{r.label(layer, 'Layer')} 3D distances",
    )
    [(count,)] = r.fetch(
        ws, sql.SQL("SELECT count(*) FROM {} AS t").format(ws.relation(result))
    )
    if count > _MOST_ROWS:
        raise ToolError(
            f"There are more than {_MOST_ROWS:,} pairs; choose a shorter maximum"
            " distance or select fewer features"
        )
    if not count:
        raise ToolError("There are no pairs of features within the distance")
    return result


@tools.tool(
    "3d_shortest_line",
    "3D shortest line",
    inputs=[LAYER, NEAR],
    outputs=[RESULT],
    params=[MAXIMUM],
)
def shortest_line_in_space(
    context: RunContext, layer: Vector, near: Vector, maximum_distance: float | None
) -> Vector:
    """Draw the shortest connection in space from each feature to the nearest other one.

    The lines have heights, all fields of the first layer, the id of the nearest feature
    in ``near_id`` and the length in space in ``distance``, in metres. Features that
    touch the nearest one get no line. If both inputs are the same layer, a feature is
    not its own neighbour.

    Heights must be in metres. Features without heights are at 0. The surface of a solid
    counts, not its inside.
    """
    ws = Workspace.of(context)
    one, other, same = _in_metres(context, layer, near)
    if maximum_distance is None:
        _check_pairs(ws, one, other)
    close = sql.SQL("true") if maximum_distance is None else _within(maximum_distance)
    attributes, names = ws.attributes(layer, "s")
    added = r.new_columns(
        {"near_id": sql.SQL("b.fid"), "distance": sql.SQL("b.away")}, names
    )
    result = ws.create_vector(
        sql.SQL(
            "SELECT s.fid, {} AS geom {} {} FROM {} AS a JOIN {} AS s ON s.fid = a.fid"
            " CROSS JOIN LATERAL (SELECT o.fid, o.geom, ST_3DDistance({}, {}) AS away"
            " FROM {} AS o WHERE {} AND {} AND {} ORDER BY 3, 1 LIMIT 1) AS b"
            " WHERE b.away > 0 ORDER BY s.fid"
        ).format(
            transformed(
                sql.SQL("ST_3DShortestLine({}, ST_Force3DZ(b.geom))").format(_A),
                one.srid,
                layer.srid,
            ),
            attributes,
            added,
            ws.relation(one),
            ws.relation(layer),
            _A,
            _O,
            ws.relation(other),
            same,
            _BOTH,
            close,
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Layer')} 3D connections",
        context=context,
    )
    if not r.count(ws, result):
        raise ToolError("No feature has another one within the distance")
    return result


@tools.tool(
    "3d_within_distance",
    "3D within distance",
    inputs=[LAYER, NEAR],
    outputs=[RESULT],
    params=[
        Param(
            "distance",
            "number",
            minimum=0,
            maximum=1e9,
            help="Largest distance in space, in metres",
        )
    ],
)
def within_distance_in_space(
    context: RunContext, layer: Vector, near: Vector, distance: float
) -> Vector:
    """Keep the features that are close to another layer in space, heights included.

    For example, trees that come too close to a power line. A feature is kept if its
    closest point is within the distance of any feature of the other layer. All fields
    stay. If both inputs are the same layer, features that are close to another one are
    kept.

    Heights must be in metres. Features without heights are at 0. The surface of a solid
    counts, not its inside. "Extract within distance" does the same on the map.
    """
    ws = Workspace.of(context)
    one, other, same = _in_metres(context, layer, near)
    attributes, _ = ws.attributes(layer, "s")
    result = ws.create_vector(
        sql.SQL(
            "SELECT s.fid, s.geom {} FROM {} AS s WHERE s.fid IN (SELECT a.fid FROM {}"
            " AS a JOIN {} AS o ON {} AND {} AND {})"
        ).format(
            attributes,
            ws.relation(layer),
            ws.relation(one),
            ws.relation(other),
            same,
            _BOTH,
            _within(distance),
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Layer')} within {distance:g} m",
        context=context,
    )
    context.log(f"{r.count(ws, result):,} of {r.count(ws, layer):,} features are kept")
    return result


# --- one feature

EACH, WHOLE = "each feature", "the layer"


@tools.tool(
    "rotate_in_3d",
    "Rotate in 3D",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "axis",
            "choice",
            "x (east)",
            choices=("x (east)", "y (north)", "z (up)"),
            help="Direction of the axis to turn around",
        ),
        Param(
            "angle",
            "number",
            90,
            minimum=-36_000,
            maximum=36_000,
            help="Degrees, counter-clockwise if the axis points towards you: around"
            " the east axis, the north side goes up",
        ),
        Param(
            "around",
            "choice",
            EACH,
            choices=(EACH, WHOLE),
            help="Where the axis is: through the middle of each feature, or of the"
            " whole layer",
        ),
    ],
)
def rotate_in_3d(
    context: RunContext, layer: Vector, axis: str, angle: float, around: str
) -> Vector:
    """Turn features around an axis in space.

    The axis goes through the middle of the box around each feature, or around all of
    them, so this point stays in place. Shapes and sizes in space do not change, but
    their outline on the map does: a flat square that is turned by 90 degrees around the
    east axis stands upright and looks like a line. Features without heights are at 0.

    Heights must be in metres. "Rotate" turns features on the map.
    """
    turn = math.radians(angle)
    c, s = math.cos(turn), math.sin(turn)
    matrix = {
        "x": [1, 0, 0, 0, c, -s, 0, s, c],
        "y": [c, 0, s, 0, 1, 0, -s, 0, c],
        "z": [c, -s, 0, s, c, 0, 0, 0, 1],
    }[axis[0]]
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    shape = sql.SQL("ST_Force3DZ({})").format(
        transformed(sql.SQL("t.geom"), layer.srid, metric)
    )
    joins = sql.SQL("")
    corners: sql.Composable = sql.SQL("ST_3DExtent({}) AS e FROM {} AS t").format(
        shape, ws.relation(layer)
    )
    if around == EACH:
        corners = sql.SQL("ST_Force3DZ({})::box3d AS e").format(
            transformed(sql.SQL("a.geom"), layer.srid, metric)
        )
    joins = sql.SQL(
        "CROSS JOIN LATERAL (SELECT (ST_XMin(b.e) + ST_XMax(b.e)) / 2 AS x,"
        " (ST_YMin(b.e) + ST_YMax(b.e)) / 2 AS y,"
        " (ST_ZMin(b.e) + ST_ZMax(b.e)) / 2 AS z FROM (SELECT {}) AS b) AS m"
    ).format(corners)
    names = "abcdefghi"
    values = {f"m{n}": float(v) for n, v in zip(names, matrix, strict=True)}
    return reshape(
        context,
        layer,
        "rotated in 3D",
        "ST_Affine(ST_Force3DZ({g}), {ma}, {mb}, {mc}, {md}, {me}, {mf}, {mg}, {mh},"
        " {mi}, m.x - ({ma} * m.x + {mb} * m.y + {mc} * m.z),"
        " m.y - ({md} * m.x + {me} * m.y + {mf} * m.z),"
        " m.z - ({mg} * m.x + {mh} * m.y + {mi} * m.z))",
        metric=True,
        joins="{centre}",
        centre=joins,
        **values,
    )


@tools.tool(
    "3d_centroid",
    "3D centroid",
    inputs=[LAYER],
    outputs=[RESULT],
)
def centroid_in_space(context: RunContext, layer: Vector) -> Vector:
    """Create a point at the centre of gravity of each feature in space.

    For points, it is the mean of their positions. Lines count by their length in space,
    and surfaces by their true area, so steep parts count more than on the map. For a
    closed solid, such as from "Extrude", it is the centre of its volume. The point can
    be outside of a feature. All fields are kept.

    Heights must be in metres. Features without heights are at 0.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    bodies = solids.counted(context, layer, solids.read_bodies(ws, layer, metric))
    return solids.replace_shapes(
        context,
        layer,
        metric,
        [],
        (
            (
                {"type": "Point", "coordinates": centre_of(ws, body).tolist()},
                body.fid,
            )
            for body in bodies
        ),
        "3D centroids",
    )


def centre_of(ws: Workspace, body: Body) -> Points:
    """Return the centre of gravity of the parts with the highest dimension."""
    parts = [*body.points, *body.lines, *(ring for face in body.faces for ring in face)]
    corners = np.concatenate(parts)
    origin = corners.mean(axis=0)
    if body.faces:
        faces = solids.as_solid(body.faces)
        found = solids.triangulate(ws, faces or body.faces, f"Feature {body.fid}")
        triangles = np.concatenate([np.empty((0, 3, 3)), *found]) - origin
        middles = triangles.sum(axis=1)
        if faces is not None:
            # Pyramids with their tips at the origin.
            volumes = np.linalg.det(triangles) if len(triangles) else np.zeros(1)
            if abs(volumes.sum()) > 0:
                return origin + volumes @ middles / volumes.sum() / 4
        weights = solids.triangle_areas(triangles)
        if weights.sum() > 0:
            return origin + weights @ middles / weights.sum() / 3
    elif body.lines:
        starts = np.concatenate([line[:-1] for line in body.lines]) - origin
        ends = np.concatenate([line[1:] for line in body.lines]) - origin
        lengths = np.linalg.norm(ends - starts, axis=1)
        if lengths.sum() > 0:
            return origin + lengths @ (starts + ends) / lengths.sum() / 2
    return origin


@tools.tool(
    "3d_line_interpolation",
    "3D line interpolation",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "position",
            "number",
            50,
            minimum=0,
            maximum=1e9,
            help="How far along the line, from its start",
        ),
        Param(
            "unit",
            "choice",
            "percent",
            choices=("percent", "metres"),
            help="Unit of the position, measured along the slope",
        ),
    ],
)
def line_interpolation_in_space(
    context: RunContext, layer: Vector, position: float, unit: str
) -> Vector:
    """Create a point at a distance along each line, measured in space.

    On steep lines, this is another place than with the length on the map. The points
    have the height of the line there, all its fields, and the length from the start in
    ``distance_3d``, in metres. Lines that are shorter than the position get no point.
    Every part of a line with several parts is measured by itself.

    Heights must be in metres. Lines without heights are at 0.
    """
    if unit == "percent" and position > 100:
        raise ToolError("position: at most 100 percent are possible")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    short = 0

    def rows() -> Iterator[tuple[Any, ...]]:
        nonlocal short
        bodies = solids.read_bodies(ws, layer, metric)
        for body in solids.counted(context, layer, bodies):
            for line in body.lines:
                steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
                along = np.concatenate([[0.0], np.cumsum(steps)])
                whole = float(along[-1])
                at = position * whole / 100 if unit == "percent" else position
                if at > whole:
                    short += 1
                    continue
                point = [float(np.interp(at, along, line[:, i])) for i in range(3)]
                yield {"type": "Point", "coordinates": point}, body.fid, at

    try:
        result = solids.replace_shapes(
            context,
            layer,
            metric,
            [("distance_3d", "double precision")],
            rows(),
            "points",
        )
    except ToolError:
        if short:
            raise ToolError("All lines are shorter than the position") from None
        raise
    if short:
        context.log(f"{short} lines are shorter than the position", "warning")
    return result


# --- heights


@tools.tool(
    "drape_on_triangles",
    "Drape on triangles",
    inputs=[
        LAYER,
        Port(
            "triangles",
            "vector",
            help='Surface of flat polygons with heights, such as from "Triangulate'
            ' surface"',
        ),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "missing",
            "number",
            None,
            minimum=-1e9,
            maximum=1e9,
            help="Height of places beside the triangles; if empty, features that reach"
            " beyond them are left out",
        )
    ],
)
def drape_on_triangles(
    context: RunContext, layer: Vector, triangles: Vector, missing: float | None
) -> Vector:
    """Lay features on a surface of triangles.

    Lines and borders get a new corner wherever they cross the edge of a triangle, so
    that they follow the surface exactly. Heights in between are those of the flat
    triangles. If several triangles are at the same place, the highest one counts.
    Upright triangles are not used. Existing heights are replaced, and all fields are
    kept. "Drape on raster" does this with a height model.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    corners = _surface(ws, triangles, metric)
    bodies = list(
        solids.counted(context, layer, solids.read_bodies(ws, layer, metric), 0.3)
    )
    paths: list[Points] = []
    for body in bodies:
        paths += body.points + body.lines + [ring for f in body.faces for ring in f]
    if not paths:
        raise ToolError(f"{r.label(layer, 'The layer')} has no features")
    draped = _draped(ws, context, paths, corners, metric)
    left = 0
    rows = []
    at = 0
    for body in bodies:
        count = len(body.points) + len(body.lines) + sum(map(len, body.faces))
        own = draped[at : at + count]
        at += count
        if any(np.isnan(path).any() for path in own):
            if missing is None:
                left += 1
                continue
            own = [np.where(np.isnan(path), missing, path) for path in own]
        rows.append((_geometry(body, own), body.fid))
    if left:
        context.log(
            f"{left} features that reach beyond the triangles were left out", "warning"
        )
    if not rows:
        raise ToolError("No feature is on the triangles")
    return solids.replace_shapes(context, layer, metric, [], rows, "draped")


def _surface(ws: Workspace, triangles: Vector, srid: int) -> Points:
    """Return the corners of all triangles that have an area on the map."""
    parts = [np.empty((0, 3, 3))]
    for body in solids.read_bodies(ws, triangles, srid):
        parts += solids.triangulate(ws, body.faces, f"Feature {body.fid}")
    corners = np.concatenate(parts)
    sides = corners[:, 1:, :2] - corners[:, :1, :2]
    size = sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0]
    corners = corners[np.abs(size) > 1e-9]
    if not len(corners):
        raise ToolError(
            f"{r.label(triangles, 'The layer with triangles')} has no polygons to use"
        )
    return corners


def _draped(
    ws: Workspace, context: RunContext, paths: list[Points], corners: Points, srid: int
) -> list[Points]:
    """Return paths with corners at the edges of triangles; NaN beside them."""
    # A point is a segment that ends where it begins.
    starts = np.concatenate([p[:-1] if len(p) > 1 else p for p in paths])[:, :2]
    ends = np.concatenate([p[1:] if len(p) > 1 else p for p in paths])[:, :2]
    sizes = [max(1, len(p) - 1) for p in paths]
    segments, _ = stage(
        ws,
        ["integer", "double precision", *["double precision"] * 3],
        ((n, *a, *b) for n, (a, b) in enumerate(zip(starts, ends, strict=True))),
    )
    boxes, _ = stage(
        ws,
        ["integer", "geometry"],
        (
            (n, f"SRID={srid};POLYGON(({','.join(f'{x!r} {y!r}' for x, y in ring)}))")
            for n, ring in enumerate(corners[:, [0, 1, 2, 0], :2].tolist())
        ),
    )
    with ws.connection() as conn:
        conn.execute(sql.SQL("CREATE INDEX ON {} USING gist (c1)").format(boxes))
        conn.execute(sql.SQL("ANALYZE {}").format(boxes))
    pairs = np.array(
        r.fetch(
            ws,
            sql.SQL(
                "SELECT s.c0, t.c0 FROM {} AS s JOIN {} AS t ON t.c1 &&"
                " ST_Expand(ST_MakeEnvelope(least(s.c1, s.c3), least(s.c2, s.c4),"
                " greatest(s.c1, s.c3), greatest(s.c2, s.c4), {}), 1e-6) ORDER BY 1, 2"
                " LIMIT 20000001"
            ).format(segments, boxes, sql.Literal(srid)),
        ),
        np.int64,
    ).reshape(-1, 2)
    if len(pairs) > 20_000_000:
        raise ToolError("The layers are too large; select fewer features")
    context.progress(0.6)
    found = _crossings(starts, ends, corners, pairs)
    result = []
    segment = 0
    for path, size in zip(paths, sizes, strict=True):
        parts = [
            _on_surface(starts[n], ends[n], found.get(n, []))
            for n in range(segment, segment + size)
        ]
        segment += size
        if len(path) == 1:
            result.append(parts[0][:1])
        else:
            result.append(np.concatenate([parts[0], *(_joined(p) for p in parts[1:])]))
    return [_closed(p, new) for p, new in zip(paths, result, strict=True)]


def _joined(part: Points) -> Points:
    return part[1:]


def _closed(path: Points, new: Points) -> Points:
    """Give the last corner of a ring the height of the first."""
    if len(path) > 1 and (path[0, :2] == path[-1, :2]).all():
        new[-1] = new[0]
    return new


Crossing = tuple[float, float, float, float]
"""Where a segment enters and leaves a triangle, from 0 to 1, and the heights there."""


def _crossings(
    starts: Points, ends: Points, corners: Points, pairs: np.ndarray[Any, Any]
) -> dict[int, list[Crossing]]:
    """Return the parts of segments that are on a triangle."""
    segment, triangle = pairs.T
    origin = corners[triangle, 0, :2]
    one = corners[triangle, 1, :2] - origin
    two = corners[triangle, 2, :2] - origin
    size = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    low, high = np.zeros(len(pairs)), np.ones(len(pairs))
    heights = np.zeros((2, len(pairs)))
    shares = []
    for place in (starts[segment], ends[segment]):
        away = place - origin
        b = (away[:, 0] * two[:, 1] - away[:, 1] * two[:, 0]) / size
        c = (one[:, 0] * away[:, 1] - one[:, 1] * away[:, 0]) / size
        shares.append(np.stack([1 - b - c, b, c]))
    first, last = shares
    # The share of each corner must not be below 0; a tiny bit is rounding.
    for a, b in zip(first + 1e-9, last + 1e-9, strict=True):
        with np.errstate(divide="ignore", invalid="ignore"):
            zero = a / (a - b)
        low = np.where((a < 0) & (b >= 0), np.maximum(low, zero), low)
        high = np.where((a >= 0) & (b < 0), np.minimum(high, zero), high)
        low = np.where((a < 0) & (b < 0), 2, low)
    z = corners[triangle, :, 2].T
    at = [(first * z).sum(axis=0), (last * z).sum(axis=0)]
    heights = [at[0] + (at[1] - at[0]) * share for share in (low, high)]
    result: dict[int, list[Crossing]] = {}
    for n in np.flatnonzero(low <= high).tolist():
        result.setdefault(int(segment[n]), []).append(
            (float(low[n]), float(high[n]), float(heights[0][n]), float(heights[1][n]))
        )
    return result


_TINY = 1e-7


def _on_surface(start: Points, end: Points, found: list[Crossing]) -> Points:
    """Return the corners of a segment on the surface.

    At each place, the highest of the triangles counts. Places beside all triangles have
    NaN as height; there is one between two triangles that have a gap.
    """
    places = [0.0]
    for place in sorted({1.0, *(v for part in found for v in part[:2])}):
        if place - places[-1] > _TINY:
            places.append(place)
    if len(places) == 1 or places[-1] < 1:
        places.append(1.0)
    if (start == end).all():
        places = [0.0]
    rows = []
    for number, place in enumerate(places):
        rows.append((place, _height(found, place)))
        # Between two corners, there can be a step or a gap.
        if number + 1 < len(places):
            middle = (place + places[number + 1]) / 2
            if math.isnan(_height(found, middle)):
                rows.append((middle, math.nan))
    share = np.array([row[0] for row in rows])[:, None]
    flat = start + (end - start) * share
    flat[share[:, 0] == 1] = end
    return np.column_stack([flat, [row[1] for row in rows]])


def _height(found: list[Crossing], place: float) -> float:
    best = math.nan
    for low, high, first, last in found:
        if low - _TINY <= place <= high + _TINY:
            share = (place - low) / (high - low) if high - low > _TINY else 0.0
            height = first + (last - first) * min(1.0, max(0.0, share))
            if not height <= best:
                best = height
    return best


def _geometry(body: Body, paths: list[Points]) -> dict[str, Any]:
    """Put draped paths together again, in the order of :func:`drape_on_triangles`."""
    points = paths[: len(body.points)]
    lines = paths[len(points) : len(points) + len(body.lines)]
    rest = iter(paths[len(points) + len(lines) :])
    faces = [[next(rest) for _ in face] for face in body.faces]
    parts: list[dict[str, Any]] = []
    if points:
        flat = [p[0].tolist() for p in points]
        parts.append({"type": "MultiPoint", "coordinates": flat})
    if lines:
        parts.append(
            {"type": "MultiLineString", "coordinates": [p.tolist() for p in lines]}
        )
    if faces:
        parts.append(solids.multipolygon(faces))
    if len(parts) == 1:
        return parts[0]
    return {"type": "GeometryCollection", "geometries": parts}


# --- buildings


@tools.tool(
    "building_heights_from_rasters",
    "Building heights from rasters",
    inputs=[
        Port("buildings", "vector", help="Outlines of buildings as polygons"),
        Port("surface", "raster", help="Surface model: heights with buildings"),
        Port("ground", "raster", help="Terrain model: heights of the ground"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param("ground_band", "integer", 1, minimum=1, help="Band of the terrain model"),
        Param(
            "roof_percentile",
            "number",
            90,
            minimum=0,
            maximum=100,
            help="Height of the roof: 50 is the middle of all cells, 100 the highest"
            " one, which can be an aerial or a tree",
        ),
        Param(
            "ground_percentile",
            "number",
            50,
            minimum=0,
            maximum=100,
            help="Height of the ground below the building: 0 is the lowest cell",
        ),
        TOUCHED,
    ],
)
def building_heights_from_rasters(
    context: RunContext,
    buildings: Vector,
    surface: Raster,
    ground: Raster,
    band: int,
    ground_band: int,
    roof_percentile: float,
    ground_percentile: float,
    all_touched: bool,
) -> Vector:
    """Find out how high buildings are from a surface model and a terrain model.

    New fields, in the unit of the rasters:

    - ``ground_height``: of the ground below the building
    - ``roof_height``: of its roof
    - ``building_height``: the difference

    Use them in "Extrude" as base and height. The fields are empty where a raster has no
    data. If no centre of a cell is in a building, the cells it touches are used. Both
    rasters need the same unit and height reference; their cells can differ. Outlines
    that are drawn too large include the ground beside the building: a higher percentile
    helps.
    """
    ws = Workspace.of(context)
    found: dict[int, list[float | None]] = {}
    for place, (raster, number, percent) in enumerate(
        ((ground, ground_band, ground_percentile), (surface, band, roof_percentile))
    ):
        small = _Small()
        with open_raster(raster) as reader:
            reader.check_band(number)
            for shape in _progress(
                ws, context, buildings, _polygons(ws, buildings, reader)
            ):
                values = [
                    part[inside & ~np.isnan(part)]
                    for _, part, inside in small.parts(
                        reader, number, shape, all_touched
                    )
                ]
                cells = np.concatenate([np.empty(0), *values])
                height = float(np.percentile(cells, percent)) if cells.size else None
                found.setdefault(shape.fid, [None, None])[place] = height
        small.report(context)
    without = sum(None in pair for pair in found.values())
    if without:
        context.log(f"{without} buildings have no heights", "warning")
    if not found:
        raise ToolError(f"{r.label(buildings, 'The layer')} has no polygons")
    return add_fields(
        ws,
        context,
        buildings,
        [
            ("ground_height", "double precision"),
            ("roof_height", "double precision"),
            ("building_height", "double precision"),
        ],
        (
            (fid, low, high, None if low is None or high is None else high - low)
            for fid, (low, high) in found.items()
        ),
        name=f"{r.label(buildings, 'Buildings')} heights",
    )
