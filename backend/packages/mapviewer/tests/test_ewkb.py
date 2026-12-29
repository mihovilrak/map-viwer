"""Tests for finding unknown heights and measures of geometries."""

import math
import struct

import pytest

from mapviewer.ewkb import fill_unknown

NAN = math.nan
Z, M, SRID = 0x80000000, 0x40000000, 0x20000000


def points(order, rows):
    return b"".join(struct.pack(f"{order}{len(row)}d", *row) for row in rows)


def shape(kind, body, flags=Z, order="<"):
    """Write one geometry: byte order, type, coordinates."""
    srid = struct.pack(f"{order}I", 3765) if flags & SRID else b""
    mark = b"\x01" if order == "<" else b"\x00"
    return mark + struct.pack(f"{order}I", kind | flags) + srid + body


def line(rows, flags=Z, order="<"):
    count = struct.pack(f"{order}I", len(rows))
    return shape(2, count + points(order, rows), flags, order)


def polygon(*rings):
    body = struct.pack("<I", len(rings))
    for ring in rings:
        body += struct.pack("<I", len(ring)) + points("<", ring)
    return shape(3, body)


def several(kind, *parts):
    return shape(kind, struct.pack("<I", len(parts)) + b"".join(parts))


@pytest.mark.parametrize(
    ("heights", "expected"),
    [
        ([1, 2, 5], [1, 2, 5]),
        # The points are at 0, 1 and 4.
        ([1, NAN, 5], [1, 2, 5]),
        ([NAN, 2, 5], [2, 2, 5]),
        ([1, NAN, NAN], [1, 1, 1]),
        ([math.inf, 2, -math.inf], [2, 2, 2]),
    ],
)
@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("flags", [Z, M, Z | SRID])
def test_heights_along_a_line(heights, expected, order, flags):
    def rows(values):
        return [(x, 0, z) for x, z in zip((0, 1, 4), values, strict=True)]

    filled = fill_unknown(line(rows(heights), flags, order))
    assert filled == line(rows(expected), flags, order)


def test_heights_and_measures_are_separate():
    unknown = line([(0, 0, 1, NAN), (1, 0, NAN, 7), (2, 0, 3, 9)], Z | M)
    expected = line([(0, 0, 1, 7), (1, 0, 2, 7), (2, 0, 3, 9)], Z | M)
    assert fill_unknown(unknown) == expected


def test_a_ring_goes_on_at_its_beginning():
    ring = [(0, 0, NAN), (4, 0, 8), (4, 4, NAN), (0, 4, 0), (0, 0, NAN)]
    filled = [(0, 0, 4), (4, 0, 8), (4, 4, 4), (0, 4, 0), (0, 0, 4)]
    assert fill_unknown(polygon(ring)) == polygon(filled)


def test_points_at_the_same_place():
    unknown = line([(0, 0, 1), (0, 0, NAN), (0, 0, 3), (5, 5, 4)])
    expected = line([(0, 0, 1), (0, 0, 2), (0, 0, 3), (5, 5, 4)])
    assert fill_unknown(unknown) == expected


def test_a_part_without_heights_gets_that_of_the_nearest_point():
    known = polygon([(0, 0, 1), (9, 0, 2), (9, 9, 3), (0, 0, 1)])
    unknown = [(9, 1, NAN), (1, 0, NAN), (9, 8, NAN), (9, 1, NAN)]
    expected = [(9, 1, 2), (1, 0, 1), (9, 8, 3), (9, 1, 2)]
    assert fill_unknown(several(6, known, polygon(unknown))) == several(
        6, known, polygon(expected)
    )
    point = shape(1, points("<", [(8, 9, NAN)]))
    assert fill_unknown(several(7, known, point)) == several(
        7, known, shape(1, points("<", [(8, 9, 3)]))
    )


@pytest.mark.parametrize("flags", [Z, Z | M])
def test_nothing_is_known(flags):
    row = (1, 2, NAN, 5)[: 2 + (flags & Z > 0) + (flags & M > 0)]
    assert fill_unknown(shape(1, points("<", [row]), flags)) is None


def test_empty_shapes_stay():
    for empty in (
        shape(1, points("<", [(NAN, NAN, NAN)])),
        line([]),
        polygon(),
        several(6),
        several(4, shape(1, points("<", [(NAN, NAN, NAN)]))),
    ):
        assert fill_unknown(empty) == empty


def test_an_unknown_type_is_refused():
    with pytest.raises(ValueError, match="type of geometry"):
        fill_unknown(shape(99, b""))
