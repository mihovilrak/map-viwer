"""Vector geometry: divide polygons into parts, and sweep one shape along another."""

from __future__ import annotations

import itertools
import struct
from collections.abc import Callable, Iterator, Sequence
from typing import LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._relations import POLYGONS as ONLY_POLYGONS
from mapviewer.library._relations import aligned, fetch
from mapviewer.library._shapes import (
    LAYER,
    POLYGONS,
    RESULT,
    added_fields,
    metric_of,
    transformed,
)
from mapviewer.library._vertices import (
    Paths,
    read_parts,
    store_shapes,
    stream,
    write_part,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

Loop = tuple[int, ...]
"""Numbers of the vertices of a polygon without holes, counter-clockwise."""


# --- parts of a special shape


_FEW = 1000
"""Triangles up to which several ways to join them are tried."""


def merge_triangles(
    points: np.ndarray, triangles: Sequence[Loop], good: Callable[[Loop], bool]
) -> list[Loop]:
    """Join triangles to larger polygons of a certain shape.

    Borders between triangles are removed one after the other, if the polygon that this
    makes is a good one. How many polygons are left depends on the order, so the best of
    a few orders is taken.

    Args:
        points: Coordinates.
        triangles: Triangles that only share whole edges.
        good: Whether a polygon has the shape that is wanted.
    """
    edges = {edge for loop in triangles for edge in _edges(loop)}
    inner = sorted((a, b) for a, b in edges if a < b and (b, a) in edges)
    lengths = {(a, b): float(np.hypot(*(points[a] - points[b]))) for a, b in inner}
    longest = sorted(inner, key=lambda edge: -lengths[edge])
    orders = [longest, longest[::-1], inner, inner[::-1]]
    if len(triangles) > _FEW:
        orders = orders[:1]
    return min((_merged(triangles, order, good) for order in orders), key=len)


def _merged(
    triangles: Sequence[Loop],
    borders: Sequence[tuple[int, int]],
    good: Callable[[Loop], bool],
) -> list[Loop]:
    pieces: dict[int, Loop] = dict(enumerate(triangles))
    owner = {edge: number for number, loop in pieces.items() for edge in _edges(loop)}
    for a, b in borders:
        if (a, b) not in owner:
            continue  # it went away together with another one
        one, other = owner[a, b], owner[b, a]
        if one == other:
            continue
        joined = _joined(pieces[one], pieces[other])
        if joined is None or not good(joined):
            continue
        for edge in (*_edges(pieces[one]), *_edges(pieces.pop(other))):
            del owner[edge]
        pieces[one] = joined
        owner.update(dict.fromkeys(_edges(joined), one))
    return list(pieces.values())


def _edges(loop: Loop) -> list[tuple[int, int]]:
    return list(zip(loop, (*loop[1:], loop[0]), strict=True))


def _joined(one: Loop, other: Loop) -> Loop | None:
    """Return two polygons as one; nothing if it would touch itself or have a hole."""
    borders = set(_edges(one)) | set(_edges(other))
    following = {a: b for a, b in borders if (b, a) not in borders}
    left = sum((b, a) not in borders for a, b in borders)
    if len(following) != left:
        return None
    start = at = min(following)
    loop = [start]
    while (at := following[at]) != start:
        loop.append(at)
    return tuple(loop) if len(loop) == left else None


def is_convex(points: np.ndarray, loop: Loop) -> bool:
    """Whether a polygon has no corner that bends inwards."""
    corners = points[list(loop)]
    steps = np.roll(corners, -1, axis=0) - corners
    after = np.roll(steps, -1, axis=0)
    turns = steps[:, 0] * after[:, 1] - steps[:, 1] * after[:, 0]
    sizes = np.hypot(*steps.T) * np.hypot(*after.T)
    return bool((turns >= -1e-12 * sizes).all())


def is_monotone(points: np.ndarray, loop: Loop, axis: int = 1) -> bool:
    """Whether every line across the axis enters and leaves a polygon only once."""
    values = points[list(loop), axis]
    values = values[values != np.roll(values, 1)]
    higher = values > np.roll(values, 1)
    return bool((higher & ~np.roll(higher, -1)).sum() == 1)


def _triangulated(
    context: RunContext, layer: Vector
) -> Iterator[list[tuple[int, int, list[np.ndarray]]]]:
    """Yield id, number of the part and triangles of all polygons, in blocks."""
    ws = Workspace.of(context)
    [(count,)] = fetch(
        ws, sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(layer))
    )
    last, done = -(2**63), 0
    while True:
        context.progress(0.9 * done / max(count, 1))
        rows = fetch(
            ws,
            sql.SQL(
                "SELECT a.fid, d.path[1], ST_AsEWKB(ST_TriangulatePolygon("
                "ST_Force2D(d.geom)), 'NDR') FROM (SELECT * FROM {} AS b"
                " WHERE b.fid > {} ORDER BY b.fid LIMIT 500) AS a"
                " CROSS JOIN LATERAL ST_Dump(ST_CollectionExtract(a.geom, 3)) AS d"
                " ORDER BY a.fid, d.path"
            ).format(ws.relation(layer), sql.Literal(last)),
        )
        if not rows:
            return
        yield [
            (fid, part or 1, [paths[0][:-1, :2] for _, paths in read_parts(bytes(s))])
            for fid, part, s in rows
        ]
        done += len({fid for fid, *_ in rows})
        last = rows[-1][0]


def partition(
    triangles: list[np.ndarray], good: Callable[[np.ndarray, Loop], bool]
) -> list[np.ndarray]:
    """Return the closed rings of the parts that a polygon is divided into.

    Args:
        triangles: The triangles that fill the polygon.
        good: Whether a part has the shape that is wanted.
    """
    if not triangles:
        return []
    corners = np.concatenate(triangles)
    points, numbers = np.unique(corners, axis=0, return_inverse=True)
    near = points - points[0]
    loops: list[Loop] = []
    for one, two, three in numbers.reshape(-1, 3).tolist():
        (ax, ay), (bx, by) = near[two] - near[one], near[three] - near[one]
        turn = ax * by - ay * bx
        if turn:
            loops.append((one, two, three) if turn > 0 else (one, three, two))
    merged = merge_triangles(near, loops, lambda loop: good(near, loop))
    return [points[[*loop, loop[0]]] for loop in merged]


def _divided(
    context: RunContext,
    layer: Vector,
    good: Callable[[np.ndarray, Loop], bool],
    name: str,
) -> Vector:
    """Divide polygons into parts of a certain shape; attributes are copied."""
    ws = Workspace.of(context)
    source = aligned(ws, context, layer, layer.srid, valid=True, only=ONLY_POLYGONS)

    def pieces() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        for rows in _triangulated(context, source):
            yield [
                (fid, write_part("polygon", [ring]), (part, number))
                for fid, part, triangles in rows
                for number, ring in enumerate(partition(triangles, good), 1)
            ]

    shapes = store_shapes(context, pieces(), ("part", "piece"))
    return _with_attributes(
        context, layer, shapes, name, {"part": "s.part::integer", "piece": _PIECE}
    )


_PIECE: LiteralString = "s.piece::integer"


def _with_attributes(
    context: RunContext,
    layer: Vector,
    shapes: sql.Identifier,
    name: str,
    fields: dict[str, LiteralString],
) -> Vector:
    """Return stored shapes ``s`` as features with the attributes of the layer ``a``."""
    ws = Workspace.of(context)
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT ST_SetSRID(s.shape, {}) AS geom {} {} FROM {} AS a"
            " JOIN {} AS s ON s.id = a.fid ORDER BY s.n"
        ).format(
            sql.Literal(layer.srid),
            attributes,
            added_fields(names, fields, {}),
            ws.relation(layer),
            shapes,
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


@tools.tool("convex_partition", "Convex partition", inputs=[POLYGONS], outputs=[RESULT])
def convex_partition(context: RunContext, layer: Vector) -> Vector:
    """Divide polygons into few parts without corners that bend inwards.

    Many calculations are simpler with such parts, and a line between two places in one
    never leaves it. Cuts only go from vertex to vertex. There are not always as few
    parts as possible, but never more than four times that number.

    The parts have the attributes of their polygon; the fields ``part`` and ``piece``
    have the position, counted from 1.
    """
    return _divided(context, layer, is_convex, "convex parts")


@tools.tool(
    "monotone_partition",
    "Monotone partition",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "direction",
            "choice",
            "south to north",
            choices=("south to north", "west to east"),
            help="South to north: every line from west to east is in a part only once",
        )
    ],
)
def monotone_partition(context: RunContext, layer: Vector, direction: str) -> Vector:
    """Divide polygons into few parts that never turn back in a direction.

    A line across the direction enters and leaves such a part only once, so it can be
    worked through from one end to the other, for example in strips. Cuts only go from
    vertex to vertex. There are not always as few parts as possible.

    The parts have the attributes of their polygon; the fields ``part`` and ``piece``
    have the position, counted from 1.
    """
    axis = 1 if direction == "south to north" else 0
    return _divided(
        context, layer, lambda p, loop: is_monotone(p, loop, axis), "monotone parts"
    )


# --- equal areas


def cut_ring(ring: np.ndarray, normal: np.ndarray, limit: float) -> np.ndarray:
    """Return the part of a ring where ``place · normal`` is at most a limit.

    The ring is not closed. Of a ring that is not convex, the result can run along the
    cut and back again, which does not change its area.
    """
    if not len(ring):
        return ring
    away = limit - ring @ normal
    after, next_away = np.roll(ring, -1, axis=0), np.roll(away, -1)
    crossing = (away > 0) != (next_away > 0)
    share = np.divide(away, away - next_away, out=np.zeros_like(away), where=crossing)
    places = np.stack([ring, ring + (after - ring) * share[:, None]], axis=1)
    return places.reshape(-1, 2)[np.stack([away > 0, crossing], axis=1).reshape(-1)]


def _size(ring: np.ndarray) -> float:
    after = np.roll(ring, -1, axis=0)
    return float((ring[:, 0] * after[:, 1] - after[:, 0] * ring[:, 1]).sum() / 2)


def _long_axis(rings: list[np.ndarray]) -> np.ndarray:
    """Return the direction in which an area is longest, from its moments."""
    moments = np.zeros((2, 2))
    area, middle = 0.0, np.zeros(2)
    for ring in rings:
        after = np.roll(ring, -1, axis=0)
        cross = ring[:, 0] * after[:, 1] - after[:, 0] * ring[:, 1]
        both = ring + after
        area += cross.sum() / 2
        middle += (both * cross[:, None]).sum(axis=0) / 6
        moments += (
            np.einsum("n,ni,nj->ij", cross, both, both)
            + np.einsum("n,ni,nj->ij", cross, ring, ring)
            + np.einsum("n,ni,nj->ij", cross, after, after)
        ) / 24
    spread = moments / area - np.outer(middle, middle) / area**2
    return np.linalg.eigh(spread)[1][:, 1]


def _limit(rings: list[np.ndarray], axis: np.ndarray, wanted: float) -> float:
    """Return where to cut an area across an axis, so that a part has some size."""

    def part(limit: float) -> float:
        return sum(_size(cut_ring(ring, axis, limit)) for ring in rings)

    # The size is a parabola between the places of two vertices.
    places = np.unique(np.concatenate(rings) @ axis)
    first, last = 0, len(places) - 1
    while last - first > 1:
        middle = (first + last) // 2
        if part(places[middle]) < wanted:
            first = middle
        else:
            last = middle
    start, end = float(places[first]), float(places[last])
    low, half, high = (part(at) for at in (start, (start + end) / 2, end))
    linear, square = 4 * half - 3 * low - high, 2 * (low + high) - 4 * half
    before, after = 0.0, 1.0
    for _ in range(50):
        share = (before + after) / 2
        if low + share * (linear + share * square) < wanted:
            before = share
        else:
            after = share
    return start + (end - start) * (before + after) / 2


def equal_cells(rings: list[np.ndarray], count: int) -> list[np.ndarray]:
    """Return convex cells that each contain the same share of an area.

    The area is cut in two across its longest direction again and again.

    Args:
        rings: Rings that are not closed; outer ones run counter-clockwise, holes
            clockwise.
        count: Number of cells.
    """
    low = np.min([ring.min(axis=0) for ring in rings], axis=0)
    high = np.max([ring.max(axis=0) for ring in rings], axis=0)
    margin = (high - low).max()
    (x1, y1), (x2, y2) = low - margin, high + margin
    cell = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    result = []
    todo = [(rings, cell, count)]
    while todo:
        rings, cell, count = todo.pop()
        if count == 1:
            result.append(cell)
            continue
        axis = _long_axis(rings)
        # Always the same direction, whatever the sign that the calculation gives.
        axis = axis if tuple(axis) > (0, 0) else -axis
        first = count // 2
        wanted = sum(map(_size, rings)) * first / count
        limit = _limit(rings, axis, wanted)
        for normal, at, share in ((-axis, -limit, count - first), (axis, limit, first)):
            parts = [cut_ring(ring, normal, at) for ring in rings]
            parts = [part for part in parts if len(part) > 2]
            todo.append((parts, cut_ring(cell, normal, at), share))
    return result


def _oriented(paths: Paths) -> list[np.ndarray]:
    """Return open rings: the outer one counter-clockwise, holes clockwise."""
    rings = [path[:-1, :2] for path in paths]
    return [
        ring if (_size(ring - ring[0]) > 0) == (i == 0) else ring[::-1]
        for i, ring in enumerate(rings)
    ]


_MOST_PARTS = 50_000
"""Most parts of equal size that are made."""


@tools.tool(
    "split_into_equal_areas",
    "Split into equal areas",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "parts",
            "integer",
            4,
            minimum=1,
            maximum=1000,
            help="Number of parts for each polygon",
        ),
        Param(
            "area",
            "number",
            None,
            minimum=0.000001,
            help="Square metres of a part, instead of their number; the number is"
            " chosen so that the parts come as close as possible to it",
        ),
    ],
)
def split_into_equal_areas(
    context: RunContext, layer: Vector, parts: int, area: float | None
) -> Vector:
    """Divide each polygon into parts that have exactly the same area.

    Every cut is a straight line across the longest direction, so the parts are as
    compact as possible. Polygons that bend can get parts that consist of several
    pieces. A feature with several polygons is divided as one area.

    The attributes are copied. The field ``piece`` has the number of the part, counted
    from 1, and ``area`` its size in square metres.
    """
    ws = Workspace.of(context)
    source = aligned(ws, context, layer, layer.srid, valid=True, only=ONLY_POLYGONS)
    metric = metric_of(context, source)

    def number(size: float) -> int:
        if area is None:
            return parts
        # The number whose parts are nearest to the size: one less or one more.
        few = max(1, int(min(size / area, 1e9)))
        return (
            few if abs(size / few - area) <= abs(size / (few + 1) - area) else few + 1
        )

    sizes = fetch(
        ws,
        sql.SQL("SELECT ST_Area({}) FROM {} AS a").format(
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            ws.relation(source),
        ),
    )
    amount = sum(number(size) for (size,) in sizes)
    if amount > _MOST_PARTS:
        raise ToolError(
            f"This would make about {amount:,.0f} parts; at most {_MOST_PARTS:,} are"
            " possible"
        )

    def cells() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        for rows in stream(context, source, metric, share=0.5):
            found = []
            for fid, shape in rows:
                context.check_cancelled()
                polygons = [p for kind, p in read_parts(shape) if kind == "polygon"]
                rings = [ring for paths in polygons for ring in _oriented(paths)]
                middle = rings[0][0]
                rings = [ring - middle for ring in rings]
                count = number(sum(map(_size, rings)))
                for i, cell in enumerate(equal_cells(rings, count), 1):
                    closed = np.concatenate([cell, cell[:1]]) + middle
                    found.append((fid, write_part("polygon", [closed]), (i,)))
            yield found

    shapes = store_shapes(context, cells(), ("piece",))
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom {} {} FROM {} AS a JOIN {} AS v ON v.fid = a.fid"
            " JOIN {} AS s ON s.id = a.fid CROSS JOIN LATERAL"
            " (SELECT ST_CollectionExtract(ST_Intersection({},"
            " ST_SetSRID(s.shape, {})), 3) AS geom OFFSET 0) AS g ORDER BY s.n"
        ).format(
            transformed(sql.Identifier("g", "geom"), metric, layer.srid),
            attributes,
            added_fields(names, {"piece": _PIECE, "area": "ST_Area(g.geom)"}, {}),
            ws.relation(layer),
            ws.relation(source),
            shapes,
            transformed(sql.Identifier("v", "geom"), layer.srid, metric),
            sql.Literal(metric),
        ),
        srid=layer.srid,
        name=f"{layer.name} divided",
        context=context,
    )


# --- sweeping

_MOST_SUMS = 5_000_000
"""Most vertices that are put together in a sum."""


def _convex_pieces(
    context: RunContext, layer: Vector, srid: int
) -> dict[int, list[np.ndarray]]:
    """Return the points, segments and convex polygons that features consist of."""
    ws = Workspace.of(context)
    source = aligned(ws, context, layer, srid, valid=True)
    pieces: dict[int, list[np.ndarray]] = {}
    for rows in stream(context, source, srid, share=0.2):
        for fid, shape in rows:
            found = pieces.setdefault(fid, [])
            for kind, paths in read_parts(shape):
                path = paths[0][:, :2]
                if kind == "point":
                    found.append(path)
                elif kind == "line":
                    found += [np.stack(pair) for pair in itertools.pairwise(path)]
    for rows in _triangulated(context, source):
        for fid, _, triangles in rows:
            pieces[fid] += [ring[:-1] for ring in partition(triangles, is_convex)]
    return pieces


@tools.tool(
    "minkowski_sum",
    "Minkowski sum",
    inputs=[
        LAYER,
        Port("shape", "vector", help="The shape to sweep; all its features together"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "origin",
            "choice",
            "centre",
            choices=("centre", "south-west corner"),
            help="Place of the shape that is moved along the features: the middle or a"
            " corner of its extent",
        )
    ],
)
def minkowski_sum(
    context: RunContext, layer: Vector, shape: Vector, origin: str
) -> Vector:
    """Create the area that a shape covers when it is moved along features.

    This is a buffer with any shape instead of a circle, for example the space that a
    ship or a building needs. The shape is moved, but not turned. For polygons, the
    whole inside counts, and holes that the shape does not fit into are closed.

    The shape keeps its size in metres, wherever it is stored. It should have few
    vertices: the time grows with their number times that of the features.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    own = ws.metric_srid(shape)
    swept = [
        piece for part in _convex_pieces(context, shape, own).values() for piece in part
    ]
    if not swept:
        raise ToolError("The shape has no features")
    places = np.concatenate(swept)
    low, high = places.min(axis=0), places.max(axis=0)
    start = (low + high) / 2 if origin == "centre" else low
    swept = [piece - start for piece in swept]
    pieces = _convex_pieces(context, layer, metric)
    amount = sum(len(p) for part in pieces.values() for p in part) * sum(
        map(len, swept)
    )
    if amount > _MOST_SUMS:
        raise ToolError(
            "The features and the shape have too many vertices together; simplify them"
        )

    def sums() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        for i, (fid, part) in enumerate(pieces.items()):
            context.progress(0.2 + 0.5 * i / len(pieces))
            yield [
                (fid, _many((one[:, None] + other[None]).reshape(-1, 2)), ())
                for one, other in itertools.product(part, swept)
            ]

    shapes = store_shapes(context, sums())
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {} FROM {} AS a JOIN (SELECT s.id,"
            " ST_CollectionExtract(ST_UnaryUnion(ST_Collect("
            "ST_ConvexHull(s.shape)))) AS geom FROM {} AS s GROUP BY s.id) AS g"
            " ON g.id = a.fid"
        ).format(
            transformed(
                sql.SQL("ST_SetSRID(g.geom, {})").format(sql.Literal(metric)),
                metric,
                layer.srid,
            ),
            attributes,
            ws.relation(layer),
            shapes,
        ),
        srid=layer.srid,
        name=f"{layer.name} swept",
        context=context,
    )


def _many(places: np.ndarray) -> bytes:
    """Return places as one multi-point."""
    points = b"".join(write_part("point", [place[None]]) for place in places)
    return struct.pack("<BII", 1, 4, len(places)) + points
