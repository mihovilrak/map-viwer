"""Change geometries in the binary form (EWKB) that PostGIS gives and takes.

Only what tools need and PostGIS has no function for: finding heights and measures
that are not known. Newer versions of GEOS write NaN for them, and many functions
of PostGIS fail, or leave out points, when they get such a geometry.
"""

from __future__ import annotations

import math
import struct
from bisect import bisect_left
from itertools import accumulate, pairwise

_Z = 0x80000000
_M = 0x40000000
_SRID = 0x20000000

# Types of geometry that are lists of others: multi types, collections, curves of
# several parts, surfaces.
_LISTS = frozenset({4, 5, 6, 7, 9, 10, 11, 12, 15, 16})
_POINT = 1
_LINES = frozenset({2, 8})
_POLYGONS = frozenset({3, 17})


class _Sequence:
    """Coordinates in a row, with their place in the bytes."""

    def __init__(self, data: bytearray, order: str, at: int, count: int, size: int):
        """Read the coordinates.

        Args:
            data: The whole geometry; changes are written to it.
            order: Byte order for :mod:`struct`.
            at: Where the first number is.
            count: Number of points.
            size: Numbers per point.
        """
        self.data = data
        self.form = f"{order}{size}d"
        self.at = at
        self.points = [
            list(struct.unpack_from(self.form, data, at + i * size * 8))
            for i in range(count)
        ]

    def write(self) -> None:
        """Put the coordinates back in their place."""
        for i, point in enumerate(self.points):
            struct.pack_into(self.form, self.data, self.at + i * len(point) * 8, *point)


def _sequences(data: bytearray) -> list[_Sequence]:
    """Return all rows of coordinates of a geometry."""
    found: list[_Sequence] = []

    def read(at: int) -> int:
        order = "<" if data[at] == 1 else ">"
        (kind,) = struct.unpack_from(f"{order}I", data, at + 1)
        at += 9 if kind & _SRID else 5
        size = 2 + bool(kind & _Z) + bool(kind & _M)
        kind &= 0xFF
        if kind not in {_POINT, *_LINES, *_POLYGONS, *_LISTS}:
            raise ValueError(f"unknown type of geometry: {kind}")

        def row(at: int, count: int) -> int:
            found.append(_Sequence(data, order, at, count, size))
            return at + count * size * 8

        if kind == _POINT:
            return row(at, 1)
        (count,) = struct.unpack_from(f"{order}I", data, at)
        at += 4
        if kind in _LINES:
            return row(at, count)
        if kind in _POLYGONS:
            for _ in range(count):
                (points,) = struct.unpack_from(f"{order}I", data, at)
                at = row(at + 4, points)
            return at
        for _ in range(count):
            at = read(at)
        return at

    read(0)
    return found


def _along(points: list[list[float]], which: int) -> None:
    """Fill unknown numbers of a row from the points before and after them."""
    known = [i for i, point in enumerate(points) if math.isfinite(point[which])]
    if not known or len(known) == len(points):
        return
    turned = points
    closed = len(points) > 2 and points[0][:2] == points[-1][:2]
    if closed:
        # The row goes on from its end to its beginning, so start where it is known.
        first = known[0]
        turned = points[first:-1] + points[: first + 1]
        known = [i for i, point in enumerate(turned) if math.isfinite(point[which])]
    lengths = list(
        accumulate((math.dist(a[:2], b[:2]) for a, b in pairwise(turned)), initial=0.0)
    )
    for i, point in enumerate(turned):
        if math.isfinite(point[which]):
            continue
        after = bisect_left(known, i)
        if after == 0 or after == len(known):
            point[which] = turned[known[0 if after == 0 else -1]][which]
            continue
        a, b = known[after - 1], known[after]
        start, end = turned[a][which], turned[b][which]
        length = lengths[b] - lengths[a]
        share = (lengths[i] - lengths[a]) / length if length else 0.5
        point[which] = start + (end - start) * share
    if closed:
        points[-1][which] = points[0][which]


def fill_unknown(geometry: bytes) -> bytes | None:
    """Give points without a known height or measure one from their neighbours.

    Along a line or ring, the value is between those of the points before and
    after it, by distance; at an open end it is that of the next point. A line or
    point where nothing is known gets the value of the nearest other point.

    Args:
        geometry: EWKB with heights, measures or both.

    Returns:
        The geometry with finite numbers only, or ``None`` if all its heights or
        all its measures are unknown. Empty geometries stay as they are.
    """
    data = bytearray(geometry)
    rows = [
        row
        for row in _sequences(data)
        # An empty point is one with NaN for x and y.
        if row.points and math.isfinite(row.points[0][0])
    ]
    if not rows:
        return geometry
    for which in range(2, len(rows[0].points[0])):
        for row in rows:
            _along(row.points, which)
        known = [p for row in rows for p in row.points if math.isfinite(p[which])]
        if not known:
            return None
        for row in rows:
            for point in row.points:
                if not math.isfinite(point[which]):
                    x, y = point[:2]
                    nearest = min(known, key=lambda p: math.dist((x, y), p[:2]))
                    point[which] = nearest[which]
    for row in rows:
        row.write()
    return bytes(data)
