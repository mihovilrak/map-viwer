"""Geometry checks and repair: the borders that polygons share."""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._shapes import transformed
from mapviewer.library._vertices import (
    Kind,
    Paths,
    change_parts,
    read_parts,
    store_shapes,
    stream,
    unless_invalid,
    write_part,
)
from mapviewer.library.geometry_checks import POLYGONS, PROBLEMS, store_problems
from mapviewer.library.geometry_repair import require_coverage, with_shapes
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

TOLERANCE = Param(
    "tolerance",
    "number",
    0.001,
    minimum=0,
    maximum=1000,
    help="Metres; a vertex that is this close to a border counts as being on it",
)
_MOST_VERTICES = 3_000_000
"""Most vertices of a layer that is worked on in Python."""


def _missing(ws: Workspace, layer: Vector, tolerance: float) -> Vector | None:
    """Find vertices on the border of a polygon that has none there.

    Args:
        ws: Workspace of the run.
        layer: Polygons.
        tolerance: Metres.

    Returns:
        Points with ``feature_id`` (the polygon without a vertex), ``near_id`` (the one
        that has it) and ``x`` and ``y`` in the system of the layer; nothing if the
        layer is empty.
    """
    if not r.count(ws, layer):
        return None
    metric = ws.metric_srid(layer)
    vertices = ws.create_vector(
        sql.SQL(
            "SELECT DISTINCT ON (a.fid, ST_X(v.geom), ST_Y(v.geom)) a.fid AS polygon,"
            " ST_X(v.geom) AS x, ST_Y(v.geom) AS y, ST_Force2D({}) AS geom"
            " FROM {} AS a CROSS JOIN LATERAL ST_DumpPoints(a.geom) AS v"
        ).format(
            transformed(sql.Identifier("v", "geom"), layer.srid, metric),
            ws.relation(layer),
        ),
        srid=metric,
    )
    sides = ws.create_vector(
        sql.SQL(
            "SELECT a.fid AS polygon, s.geom FROM {} AS a CROSS JOIN LATERAL"
            " ST_DumpSegments(ST_Force2D(ST_Boundary({}))) AS s"
        ).format(
            ws.relation(layer),
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
        ),
        srid=metric,
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT s.polygon AS feature_id, min(v.polygon) AS near_id, v.x, v.y,"
            " (array_agg(v.geom ORDER BY v.polygon))[1] AS geom"
            " FROM {sides} AS s JOIN {vertices} AS v ON v.polygon <> s.polygon"
            " AND ST_DWithin(s.geom, v.geom, {limit}) WHERE NOT EXISTS ("
            "SELECT 1 FROM {vertices} AS o WHERE o.polygon = s.polygon"
            " AND ST_DWithin(o.geom, v.geom, {limit}))"
            " GROUP BY s.polygon, v.x, v.y ORDER BY 1, 3, 4"
        ).format(
            sides=ws.relation(sides),
            vertices=ws.relation(vertices),
            limit=sql.Literal(tolerance),
        ),
        srid=metric,
    )


@tools.tool(
    "check_missing_border_vertices",
    "Check missing border vertices",
    inputs=[POLYGONS],
    outputs=[PROBLEMS],
    params=[TOLERANCE],
)
def check_missing_border_vertices(
    context: RunContext, layer: Vector, tolerance: float
) -> Vector:
    """Find vertices of polygons on the border of a neighbour that has none there.

    Such borders look the same on the map, but gaps and overlaps appear as soon as the
    layer is simplified or moved to another coordinate system. ``feature_id`` is the
    polygon where the vertex is missing and ``near_id`` the one that has it. "Add
    missing border vertices" repairs this.
    """
    ws = Workspace.of(context)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    name = f"{layer.name} missing vertices"
    found = _missing(ws, layer, tolerance)
    if found is None:
        query = sql.SQL("SELECT a.fid AS feature_id, a.geom FROM {} AS a").format(
            ws.relation(layer)
        )
        return store_problems(ws, context, query, layer.srid, name)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT m.feature_id, 'No vertex at a corner of feature ' || m.near_id"
            " AS problem, m.near_id, ST_SetSRID(ST_MakePoint(m.x, m.y), {}) AS geom"
            " FROM {} AS m ORDER BY m.feature_id, m.fid"
        ).format(sql.Literal(layer.srid), ws.relation(found)),
        layer.srid,
        name,
    )


def _nearest_side(path: np.ndarray, place: np.ndarray) -> tuple[float, int, float]:
    """Return the distance to a path, the number of the segment and the share of it."""
    steps = path[1:, :2] - path[:-1, :2]
    sizes = (steps * steps).sum(axis=1)
    along = ((place - path[:-1, :2]) * steps).sum(axis=1)
    share = np.clip(
        np.divide(along, sizes, out=np.zeros_like(along), where=sizes > 0), 0, 1
    )
    away = np.hypot(*(path[:-1, :2] + steps * share[:, None] - place).T)
    number = int(away.argmin())
    return float(away[number]), number, float(share[number])


def add_vertices(shape: bytes, places: np.ndarray) -> bytes | None:
    """Put vertices into the outline of a geometry (EWKB), each where it is nearest.

    Heights and measures of the new vertices lie between those of their neighbours.
    """
    rings = [path for _, paths in read_parts(shape) for path in paths]
    added: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    for place in places:
        _, side, share, number = min(
            (*_nearest_side(ring, place), i) for i, ring in enumerate(rings)
        )
        ring = rings[number]
        vertex = ring[side] + (ring[side + 1] - ring[side]) * share
        vertex[:2] = place
        added.setdefault(number, []).append((side, share, vertex))
    current = -1

    def change(_kind: Kind, paths: Paths) -> Paths:
        nonlocal current
        result = []
        for path in paths:
            current += 1
            new = sorted(added.get(current, ()), key=lambda item: item[:2])
            at = [side + 1 for side, _, _ in new]
            result.append(
                np.insert(path, at, [v for *_, v in new], axis=0) if new else path
            )
        return result

    return change_parts(shape, change)


@tools.tool(
    "add_missing_border_vertices",
    "Add missing border vertices",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[TOLERANCE],
)
def add_missing_border_vertices(
    context: RunContext, layer: Vector, tolerance: float
) -> Vector:
    """Give polygons a vertex wherever a neighbour has one on their border.

    Afterwards neighbours have the same vertices, as "Simplify coverage" and other tools
    need them. A border moves by at most the tolerance, to the exact place of the
    vertex. Gaps and overlaps that are wider stay: use "Clean coverage" for them.
    """
    ws = Workspace.of(context)
    source = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    missing = _missing(ws, source, tolerance)
    places: dict[int, list[tuple[float, float]]] = {}
    if missing is not None:
        for fid, x, y in r.fetch(
            ws,
            sql.SQL("SELECT m.feature_id, m.x, m.y FROM {} AS m ORDER BY m.fid").format(
                ws.relation(missing)
            ),
        ):
            places.setdefault(fid, []).append((x, y))
    context.log(f"{sum(map(len, places.values()))} vertices added")

    def shapes() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        for rows in stream(context, source, layer.srid):
            new = (
                (fid, add_vertices(shape, np.array(places[fid])))
                for fid, shape in rows
                if fid in places
            )
            yield [(fid, shape, ()) for fid, shape in new if shape is not None]

    stored = store_shapes(context, shapes())
    result = with_shapes(
        ws,
        context,
        source,
        sql.SQL("coalesce(ST_SetSRID(s.shape, {}), a.geom)").format(
            sql.Literal(layer.srid)
        ),
        "with border vertices",
        joins=sql.SQL("LEFT JOIN {} AS s ON s.id = a.fid").format(stored),
    )
    return unless_invalid(context, source, result)


# --- borders as lines


def _directed(shape: bytes) -> list[np.ndarray]:
    """Return the rings of polygons so that their inside is on the left."""
    rings = []
    for _, paths in read_parts(shape):
        for number, path in enumerate(paths):
            ring = path[:, :2]
            near = ring - ring[0]
            size = (near[:-1, 0] * near[1:, 1] - near[1:, 0] * near[:-1, 1]).sum()
            rings.append(ring if (size > 0) == (number == 0) else ring[::-1])
    return rings


def border_lines(
    rings: list[np.ndarray], owners: list[int]
) -> list[tuple[np.ndarray, int, int]]:
    """Return the borders between polygons as single lines.

    A line goes on until three or more borders meet. The polygon with the lower id is on
    its left; borders to the outside have their polygon there.

    Args:
        rings: Closed rings with their polygon on the left.
        owners: Id of the polygon of each ring; more than zero.

    Returns:
        Vertices, and the ids on the left and on the right; 0 for the outside.

    Raises:
        ToolError: If two polygons are on the same side of a border.
    """
    if not rings:
        return []
    ends = np.concatenate([np.concatenate([r[:-1], r[1:]], axis=1) for r in rings])
    ids = np.repeat(owners, [len(ring) - 1 for ring in rings])
    points, numbers = np.unique(ends.reshape(-1, 2), axis=0, return_inverse=True)
    pairs = numbers.reshape(-1, 2)
    keep = pairs[:, 0] != pairs[:, 1]
    pairs, ids = pairs[keep], ids[keep]
    sides: dict[tuple[int, int], int] = {}
    for (a, b), owner in zip(pairs.tolist(), ids.tolist(), strict=True):
        if (a, b) in sides:
            raise ToolError('Some polygons overlap; use "Clean coverage" first')
        sides[a, b] = owner
    around: dict[int, list[int]] = {}
    for a, b in sides:
        if a < b or (b, a) not in sides:
            around.setdefault(a, []).append(b)
            around.setdefault(b, []).append(a)

    def between(a: int, b: int) -> tuple[int, int]:
        return sides.get((a, b), 0), sides.get((b, a), 0)

    def goes_on(a: int, b: int) -> int | None:
        """Return the next place of a line, unless it ends here."""
        if len(around[b]) != 2:
            return None
        after = sum(around[b]) - a
        return after if after != a and between(a, b) == between(b, after) else None

    done: set[tuple[int, int]] = set()
    lines = []
    knots = [p for p in sorted(around) if any(goes_on(n, p) is None for n in around[p])]
    for start in (*knots, *sorted(around)):  # what is left are closed rings
        for following in sorted(around[start]):
            if (start, following) in done:
                continue
            way = [start, following]
            while way[-1] != start and (after := goes_on(*way[-2:])) is not None:
                way.append(after)
            done |= {
                pair for a, b in itertools.pairwise(way) for pair in ((a, b), (b, a))
            }
            left, right = between(start, following)
            if not left or (right and right < left):
                left, right, way = right, left, way[::-1]
            lines.append((points[way], left, right))
    return lines


@tools.tool(
    "coverage_edges",
    "Coverage edges",
    inputs=[POLYGONS],
    outputs=[r.RESULT],
    params=[
        Param(
            "edges",
            "choice",
            "all",
            choices=("all", "shared", "outer"),
            help="Shared borders lie between two polygons, outer ones have a polygon on"
            " one side only",
        )
    ],
)
def coverage_edges(context: RunContext, layer: Vector, edges: str) -> Vector:
    """Turn the borders of neighbouring polygons into lines, each of them once.

    This suits maps where every border is drawn in the same way, or where borders have
    attributes of their own. "Polygons to lines" gives shared borders twice.

    A line goes on until three borders meet. ``left_id`` and ``right_id`` are the
    polygons on both sides, seen in the direction of the line, and are empty outside;
    ``border_length`` is in metres. The borders have to match first: use "Clean
    coverage" if they do not.
    """
    ws = Workspace.of(context)
    source = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    require_coverage(ws, source)
    rings: list[np.ndarray] = []
    owners: list[int] = []
    amount = 0
    for rows in stream(context, source, layer.srid, share=0.5):
        for fid, shape in rows:
            found = _directed(shape)
            amount += sum(map(len, found))
            rings += found
            owners += [fid] * len(found)
        if amount > _MOST_VERTICES:
            raise ToolError(
                f"The polygons have more than {_MOST_VERTICES:,} vertices; simplify"
                " them or select fewer"
            )
    lines = [
        line
        for line in border_lines(rings, owners)
        if edges == "all" or (line[2] > 0) == (edges == "shared")
    ]
    stored = store_shapes(
        context,
        iter(
            [
                [
                    (i, write_part("line", [path]), (left, right or None))
                    for i, (path, left, right) in enumerate(lines, 1)
                ]
            ]
        ),
        ("left", "right"),
    )
    space = r.Space.of(ws, layer.srid)
    shape = sql.SQL("ST_SetSRID(s.shape, {})").format(sql.Literal(layer.srid))
    return ws.create_vector(
        sql.SQL(
            'SELECT {} AS geom, s."left"::integer AS left_id,'
            ' s."right"::integer AS right_id, {} AS border_length'
            " FROM {} AS s ORDER BY s.n"
        ).format(shape, space.length(shape), stored),
        srid=layer.srid,
        name=f"{layer.name} edges",
        context=context,
    )
