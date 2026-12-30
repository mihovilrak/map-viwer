"""Vector geometry: hulls with an alpha value, and triangles that keep lines."""

from __future__ import annotations

import struct
from collections import deque
from collections.abc import Iterator
from fractions import Fraction
from typing import Any

import numpy as np
from psycopg import sql
from scipy.spatial import Delaunay, KDTree, QhullError

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._relations import aligned, comparable, fetch
from mapviewer.library._shapes import (
    GROUP,
    LAYER,
    RESULT,
    added_fields,
    metric_of,
    transformed,
)
from mapviewer.library._vertices import store_shapes, write_part
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

_MOST_POINTS = 500_000
"""Most vertices that are connected to triangles."""


def _check_count(count: int) -> None:
    if count > _MOST_POINTS:
        raise ToolError(
            f"The features have {count:,} vertices; at most {_MOST_POINTS:,} are"
            " possible"
        )


def triangles_between(points: np.ndarray) -> np.ndarray:
    """Return the Delaunay triangles of points, as three numbers of points each.

    There are none if all points are on one line.
    """
    if len(points) < 3:
        return np.empty((0, 3), np.int64)
    # Numbers near zero are more exact.
    near = points - points.mean(axis=0)
    try:
        simplices = Delaunay(near).simplices.astype(np.int64)
    except QhullError:
        return np.empty((0, 3), np.int64)
    a, b, c = (near[simplices[:, i]] for i in range(3))
    turn = _turns(a, b, c)
    # Points on one line at the border can give triangles that are nearly flat.
    for i in np.flatnonzero(np.abs(turn) <= 1e-13 * np.abs(near).max() ** 2):
        turn[i] = _side(*(tuple(p[i].tolist()) for p in (a, b, c)))
    simplices[turn < 0] = simplices[turn < 0][:, ::-1]
    return simplices[turn != 0]


def _turns(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    first, second = b - a, c - a
    return first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]


def _side(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> int:
    """Return 1 if c is on the left of the line from a to b, -1 on the right."""
    one, two = (b[0] - a[0]) * (c[1] - a[1]), (b[1] - a[1]) * (c[0] - a[0])
    turn: Any = one - two
    if abs(turn) <= 1e-14 * (abs(one) + abs(two)):
        x, y = Fraction(a[0]), Fraction(a[1])
        turn = (b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)
    return (turn > 0) - (turn < 0)


# --- alpha shapes


def circle_radii(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return the radius of the circle through the corners of each triangle."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    sides = [np.hypot(*(p - q).T) for p, q in ((a, b), (b, c), (c, a))]
    return sides[0] * sides[1] * sides[2] / (2 * np.abs(_turns(a, b, c)))


def smallest_radius(triangles: np.ndarray, radii: np.ndarray) -> float:
    """Return the smallest radius whose hull is in one piece and has all points."""
    order = np.argsort(radii, kind="stable")
    parent = list(range(len(triangles)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[tuple[int, int], int] = {}
    missing = set(np.unique(triangles).tolist())
    pieces = 0
    corners = triangles.tolist()
    for place, number in enumerate(order.tolist()):
        one, two, three = corners[number]
        missing -= {one, two, three}
        pieces += 1
        for edge in ((one, two), (two, three), (three, one)):
            other = owner.setdefault((min(edge), max(edge)), number)
            if root(other) != root(number):
                parent[root(other)] = root(number)
                pieces -= 1
        last = place + 1 == len(order)
        # Triangles with the same radius come together.
        if (last or radii[order[place + 1]] > radii[number] * (1 + 1e-9)) and (
            pieces == 1 and not missing
        ):
            return float(radii[number])
    return float(radii.max())


def border_of(triangles: np.ndarray) -> np.ndarray:
    """Return the edges, as pairs of points, that belong to one triangle only."""
    edges = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    _, first, count = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    return edges[first[count == 1]]


def _alpha_shapes(
    context: RunContext, layer: Vector, field: str | None, radius: float | None
) -> Vector:
    """Create the hull of all vertices, or of each group.

    Args:
        context: Context of the run.
        layer: Layer to read.
        field: Field to group by.
        radius: Metres; the smallest that suits if ``None``.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    value: sql.Composable = sql.SQL("NULL::text")
    if field is not None:
        value = comparable(ws.column(layer, field), identifier("a", field))
    grouped = sql.SQL(
        "SELECT a.fid, dense_rank() OVER (ORDER BY {}) AS n, a.geom FROM {} AS a"
        " WHERE NOT ST_IsEmpty(a.geom)"
    ).format(value, ws.relation(layer))
    [(vertices,)] = fetch(
        ws,
        sql.SQL(
            "SELECT coalesce(sum(ST_NPoints(g.geom)), 0)::bigint FROM ({}) AS g"
        ).format(grouped),
    )
    _check_count(vertices)
    rows = fetch(
        ws,
        sql.SQL(
            "SELECT DISTINCT g.n, ST_X(p.geom), ST_Y(p.geom) FROM ({}) AS g"
            " CROSS JOIN LATERAL ST_DumpPoints({}) AS p"
            " WHERE NOT ST_IsEmpty(p.geom) ORDER BY 1, 2, 3"
        ).format(grouped, transformed(sql.Identifier("g", "geom"), layer.srid, metric)),
    )
    table = np.array(rows, dtype=float).reshape(-1, 3)
    borders = np.flatnonzero(np.diff(table[:, 0])) + 1
    flat = 0

    def hulls() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        nonlocal flat
        for part in np.split(table, borders):
            context.check_cancelled()
            points = part[:, 1:]
            triangles = triangles_between(points)
            if not len(triangles):
                flat += 1
                continue
            radii = circle_radii(points, triangles)
            limit = smallest_radius(triangles, radii) if radius is None else radius
            edges = border_of(triangles[radii <= limit * (1 + 1e-9)])
            lines = [write_part("line", [points[edge]]) for edge in edges]
            shape = struct.pack("<BII", 1, 5, len(lines)) + b"".join(lines)
            yield [(int(part[0, 0]), shape, (limit,))]

    shapes = store_shapes(context, hulls(), ("radius",))
    if flat:
        context.log(
            f"{flat} hulls are missing: too few points, or all on one line",
            "warning",
        )
    key: sql.Composable = sql.SQL("")
    names = []
    if field is not None:
        names = [field]
        key = sql.SQL(", {} AS {}").format(identifier("a", field), identifier(field))
    return ws.create_vector(
        sql.SQL(
            "SELECT {shape} AS geom {key} {fields} FROM (SELECT o.n, min(o.fid) AS fid,"
            " count(*)::integer AS many FROM ({grouped}) AS o GROUP BY o.n) AS g"
            " JOIN {layer} AS a ON a.fid = g.fid JOIN {shapes} AS s ON s.id = g.n"
            " ORDER BY g.n"
        ).format(
            shape=transformed(
                sql.SQL("ST_BuildArea(ST_SetSRID(s.shape, {}))").format(
                    sql.Literal(metric)
                ),
                metric,
                layer.srid,
            ),
            key=key,
            fields=added_fields(names, {"count": "g.many", "radius": "s.radius"}, {}),
            grouped=grouped,
            layer=ws.relation(layer),
            shapes=shapes,
        ),
        srid=layer.srid,
        name=f"{layer.name} alpha shape",
        context=context,
    )


@tools.tool(
    "alpha_shape",
    "Alpha shape",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "radius",
            "number",
            100.0,
            minimum=0.000001,
            help="Metres; a circle of this size cannot get into the hull without"
            " touching a point. Smaller values follow the points more closely",
        ),
        GROUP,
    ],
)
def alpha_shape(
    context: RunContext, layer: Vector, radius: float, field: str | None
) -> Vector:
    """Create a hull around points that follows their outline, with holes.

    Different from "Concave hull of layer", the level of detail is a size in metres, so
    it means the same in every layer, and the hull can fall into several pieces. Points
    that are farther than that from others are not in it.

    For lines and polygons, all vertices are used. The field ``count`` has the number of
    features. "Optimal alpha shape" chooses the radius by itself.
    """
    return _alpha_shapes(context, layer, field, radius)


@tools.tool(
    "optimal_alpha_shape",
    "Optimal alpha shape",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[GROUP],
)
def optimal_alpha_shape(
    context: RunContext, layer: Vector, field: str | None
) -> Vector:
    """Create the closest hull around points that is in one piece and has all points.

    This is the "Alpha shape" with the smallest radius for which no point is left out
    and the hull does not fall apart; the field ``radius`` has it, in metres. One point
    far away from the others makes the hull coarse everywhere.

    For lines and polygons, all vertices are used. The field ``count`` has the number of
    features.
    """
    return _alpha_shapes(context, layer, field, None)


# --- triangles that keep lines


_TOO_CLOSE = (
    "Some vertices are too close to each other to connect them; round the coordinates"
    ' with "Reduce precision" first'
)


class Mesh:
    """Triangles that can be changed so that they have certain edges.

    Attributes:
        opposite: The third corner of the triangle on the left of each directed edge.
    """

    def __init__(self, points: np.ndarray, triangles: np.ndarray) -> None:
        """Take over triangles whose corners run counter-clockwise."""
        self.points: list[tuple[float, float]] = [tuple(p) for p in points.tolist()]
        self.opposite: dict[tuple[int, int], int] = {}
        self.around: list[set[int]] = [set() for _ in self.points]
        self.fixed: set[tuple[int, int]] = set()
        for corners in triangles.tolist():
            self._add(*corners)
        if len(self.opposite) != triangles.size or not all(self.around):
            raise ToolError(_TOO_CLOSE)

    def _add(self, a: int, b: int, c: int) -> None:
        for one, two, three in ((a, b, c), (b, c, a), (c, a, b)):
            self.opposite[one, two] = three
            self.around[one].add(two)
            self.around[two].add(one)

    def triangles(self) -> list[tuple[int, int, int]]:
        """Return the corners of all triangles."""
        return [(a, b, c) for (a, b), c in self.opposite.items() if a < b and a < c]

    def side(self, a: int, b: int, c: int) -> int:
        """Return 1 if c is on the left of the line from a to b, -1 on the right."""
        return _side(self.points[a], self.points[b], self.points[c])

    def _crossed(self, a: int, b: int) -> list[tuple[int, int]] | int:
        """Return the edges between two points, or a point that is in the way."""
        for v in self.around[a]:
            w = self.opposite.get((a, v))
            for corner in (v, w):
                if (
                    corner is not None
                    and not self.side(a, b, corner)
                    and self._between(a, corner, b)
                ):
                    return corner
            if w is not None and self.side(a, b, v) < 0 < self.side(a, b, w):
                break
        else:
            raise ToolError(_TOO_CLOSE)
        found = [(v, w)]
        while (u := self.opposite.get((w, v))) != b:
            if u is None:
                raise ToolError(_TOO_CLOSE)
            side = self.side(a, b, u)
            if side == 0:
                return u
            v, w = (v, u) if side > 0 else (u, w)
            found.append((v, w))
        return found

    def _between(self, a: int, c: int, b: int) -> bool:
        (ax, ay), (bx, by), (cx, cy) = self.points[a], self.points[b], self.points[c]
        return (cx - ax) * (bx - ax) + (cy - ay) * (by - ay) > 0

    def _flip(self, p: int, q: int) -> tuple[int, int]:
        """Replace an edge between two triangles by the other diagonal."""
        r, s = self.opposite[p, q], self.opposite[q, p]
        for edge in ((p, q), (q, r), (r, p), (q, p), (p, s), (s, q)):
            del self.opposite[edge]
        self.around[p].discard(q)
        self.around[q].discard(p)
        self._add(s, q, r)
        self._add(r, p, s)
        return r, s

    def _is_convex(self, p: int, q: int) -> bool:
        r, s = self.opposite[p, q], self.opposite[q, p]
        return self.side(s, r, p) * self.side(s, r, q) < 0

    def _is_best(self, p: int, q: int) -> bool:
        """Whether the circle through one triangle does not contain the other."""
        r, s = self.opposite[p, q], self.opposite[q, p]
        (sx, sy) = self.points[s]
        rows = [(x - sx, y - sy) for x, y in (self.points[i] for i in (p, q, r))]
        (ax, ay), (bx, by), (cx, cy) = rows
        a, b, c = (x * x + y * y for x, y in rows)
        inside = (
            a * (bx * cy - by * cx) - b * (ax * cy - ay * cx) + c * (ax * by - ay * bx)
        )
        return inside <= 1e-10 * (
            a * abs(bx * cy) + b * abs(ax * cy) + c * abs(ax * by)
        )

    def connect(self, a: int, b: int) -> None:
        """Make sure that there is an edge between two points, and keep it.

        If other points are on the way, there is one edge from each to the next.

        Raises:
            ToolError: If the points are too close together for the calculation.
        """
        todo = [(a, b)]
        while todo:
            a, b = todo.pop()
            if b not in self.around[a]:
                crossed = self._crossed(a, b)
                if isinstance(crossed, int):
                    todo += [(crossed, b), (a, crossed)]
                    continue
                self._clear(a, b, deque(crossed))
            self.fixed |= {(a, b), (b, a)}

    def _clear(self, a: int, b: int, crossed: deque[tuple[int, int]]) -> None:
        """Turn all edges that cross the line from a to b (Sloan, 1993)."""
        new: list[tuple[int, int]] = []
        most = 50 * len(crossed) ** 2 + 100
        while crossed:
            most -= 1
            if not most:
                raise ToolError(_TOO_CLOSE)
            p, q = crossed.popleft()
            if not self._is_convex(p, q):
                crossed.append((p, q))
                continue
            r, s = self._flip(p, q)
            if {r, s} != {a, b} and self.side(a, b, r) * self.side(a, b, s) < 0:
                crossed.append((r, s))
            else:
                new.append((r, s))
        # Lawson: after each turn, the four edges around it may have to be turned too.
        while new:
            p, q = new.pop()
            if (
                {p, q} == {a, b}
                or (p, q) in self.fixed
                or not {(p, q), (q, p)} <= self.opposite.keys()
                or self._is_best(p, q)
                or not self._is_convex(p, q)
            ):
                continue
            r, s = self._flip(p, q)
            new += [(p, s), (s, q), (q, r), (r, p)]


def connected(
    context: RunContext, points: np.ndarray, lines: np.ndarray
) -> list[tuple[int, int, int]]:
    """Return triangles between points that have some lines as edges.

    Args:
        context: Stops the work if the run is cancelled.
        points: Coordinates; all different.
        lines: Pairs of points; the lines do not cross.

    Raises:
        ToolError: If there are no triangles, or points are too close together.
    """
    triangles = triangles_between(points)
    if not len(triangles):
        raise ToolError("All points are on one line")
    mesh = Mesh(points - points.mean(axis=0), triangles)
    for i, (a, b) in enumerate(lines.tolist()):
        if i % 1000 == 0:
            context.progress(0.8 * i / len(lines))
        if a != b:
            mesh.connect(a, b)
    return mesh.triangles()


def _known_heights(
    points: np.ndarray, numbers: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Return a height for each point: the first that is known, or a neighbour's."""
    known = np.isfinite(z)
    heights = np.full(len(points), np.nan)
    found, first = np.unique(numbers[known], return_index=True)
    heights[found] = z[known][first]
    missing = np.isnan(heights)
    if missing.any():
        _, nearest = KDTree(points[~missing]).query(points[missing])
        heights[missing] = heights[~missing][nearest]
    return heights


@tools.tool(
    "constrained_triangulation",
    "Constrained triangulation",
    inputs=[LAYER],
    outputs=[RESULT],
)
def constrained_triangulation(context: RunContext, layer: Vector) -> Vector:
    """Connect all vertices to triangles that keep the lines and outlines as edges.

    Points, lines and polygons are used together. The triangles are as regular as the
    lines allow, and cover the whole area between the outermost vertices. Lines are
    split where they cross. Heights stay, so lines such as ridges, streams and the edges
    of roads become exact in a surface made of heights.

    The triangles have no fields. "Triangulate polygons" fills only the inside of
    polygons.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    source = aligned(ws, context, layer, metric)
    [(vertices, high)] = fetch(
        ws,
        sql.SQL(
            "SELECT coalesce(sum(ST_NPoints(a.geom)), 0)::bigint,"
            " bool_and(ST_HasZ(a.geom)) FROM {} AS a WHERE NOT ST_IsEmpty(a.geom)"
        ).format(ws.relation(source)),
    )
    _check_count(vertices)
    rows = fetch(
        ws,
        sql.SQL(
            "WITH parts AS MATERIALIZED (SELECT d.geom FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump(a.geom) AS d WHERE NOT ST_IsEmpty(d.geom)),"
            " noded AS (SELECT ST_UnaryUnion(ST_Collect(CASE ST_Dimension(p.geom)"
            " WHEN 2 THEN ST_Boundary(p.geom) ELSE p.geom END)) AS geom FROM parts AS p"
            " WHERE ST_Dimension(p.geom) > 0)"
            " SELECT 0, v.path, ST_X(v.geom), ST_Y(v.geom), ST_Z(v.geom)"
            " FROM parts AS p CROSS JOIN LATERAL ST_DumpPoints(p.geom) AS v"
            " WHERE NOT ST_IsEmpty(v.geom)"
            " UNION ALL SELECT 1, l.path || s.path || e.n, ST_X(e.g), ST_Y(e.g),"
            " ST_Z(e.g) FROM noded AS n CROSS JOIN LATERAL ST_Dump(n.geom) AS l"
            " CROSS JOIN LATERAL ST_DumpSegments(l.geom) AS s CROSS JOIN LATERAL"
            " (VALUES (1, ST_StartPoint(s.geom)), (2, ST_EndPoint(s.geom))) AS e(n, g)"
            " ORDER BY 1, 2, 3, 4, 5"
        ).format(ws.relation(source)),
    )
    table = np.array([(row[0], *row[2:]) for row in rows], dtype=float).reshape(-1, 4)
    points, numbers = np.unique(table[:, 1:3], axis=0, return_inverse=True)
    if len(points) < 3:
        raise ToolError("At least three points are needed")
    heights = _known_heights(points, numbers, table[:, 3]) if high else None
    ends = numbers[table[:, 0] == 1].reshape(-1, 2)
    found = connected(context, points, ends)

    def shapes() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        flags = 0
        corners = points
        if heights is not None:
            flags = 0x80000000
            corners = np.column_stack([points, heights])
        rows = []
        for number, (a, b, c) in enumerate(found, 1):
            ring = corners[[a, b, c, a]]
            rows.append((number, write_part("polygon", [ring], flags), ()))
        yield rows

    stored = store_shapes(context, shapes())
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom FROM {} AS s ORDER BY s.n").format(
            transformed(
                sql.SQL("ST_SetSRID(s.shape, {})").format(sql.Literal(metric)),
                metric,
                layer.srid,
            ),
            stored,
        ),
        srid=layer.srid,
        name=f"{layer.name} triangles",
        context=context,
    )
