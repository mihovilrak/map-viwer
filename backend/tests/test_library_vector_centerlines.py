"""Integration: the middle lines of long polygons."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_centerlines import (
    _inside,
    _spaced,
    default_spacing,
    longest_way,
    middle_line,
)
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]


def ring(*places: tuple[float, float]) -> np.ndarray:
    return np.array([*places, places[0]], float)


def length(line: np.ndarray) -> float:
    return float(np.hypot(*np.diff(line, axis=0).T).sum())


STRIP = ring((0, 0), (100, 0), (100, 10), (0, 10))
CORNER = ring((0, 0), (100, 0), (100, 100), (90, 100), (90, 10), (0, 10))


# --- the calculation


@pytest.mark.parametrize("spacing", [4, 1])
def test_strip(spacing: float) -> None:
    """The line is in the middle, from side to side, and leads into no corner."""
    line = middle_line([STRIP], spacing, extend=True)
    assert line[:, 1] == pytest.approx(np.full(len(line), 5))
    assert sorted(line[[0, -1], 0]) == pytest.approx([0, 100])
    short = middle_line([STRIP], spacing, extend=False)
    # it stops where the circle that fits in touches the end
    assert sorted(short[[0, -1], 0]) == pytest.approx([5, 95], abs=1)


def test_line_around_a_corner() -> None:
    """At the bend the line is a parabola around the inner corner.

    It has the same distance from (90, 10) and from the side y = 0, so it is
    y = ((x - 90)² + 100) / 20, up to the diagonal x + y = 100.
    """
    end = 80 + math.sqrt(200)
    assert end + ((end - 90) ** 2 + 100) / 20 == pytest.approx(100)
    x = np.linspace(90, end, 100_001)
    y = ((x - 90) ** 2 + 100) / 20
    exact = 2 * (90 + length(np.column_stack([x, y])))
    line = middle_line([CORNER], 1, extend=True)
    assert length(line) == pytest.approx(exact, rel=1e-3)
    bend = line[(line[:, 0] > 90) & (line[:, 0] < end)]
    assert len(bend) > 3
    assert bend[:, 1] == pytest.approx(((bend[:, 0] - 90) ** 2 + 100) / 20, abs=0.05)


def test_wedge() -> None:
    """The line of a wedge leads into its tip, but not into its blunt corners."""
    line = middle_line([ring((0, 0), (100, -5), (100, 5))], 1, extend=True)
    assert line[:, 1] == pytest.approx(np.zeros(len(line)), abs=1e-6)
    assert sorted(line[[0, -1], 0]) == pytest.approx([0, 100], abs=0.1)


def test_polygons_without_a_long_side() -> None:
    square = ring((0, 0), (10, 0), (10, 10), (0, 10))
    assert length(middle_line([square], 1, extend=False)) > 0
    # Nothing is inside of a polygon without a width.
    assert len(middle_line([ring((0, 0), (5, 0), (9, 0))], 1, extend=True)) == 0


def test_points_on_the_outline() -> None:
    assert _spaced(ring((0, 0), (4, 0), (4, 3)), 2).tolist() == approx_places(
        [(0, 0), (2, 0), (4, 0), (4, 1.5), (4, 3), (4 - 4 / 3, 2), (4 / 3, 1)]
    )
    # The usual width of a strip is 10 m. Holes are not part of the area.
    assert default_spacing([STRIP]) == pytest.approx(1000 / 220 / 2)
    hole = ring((10, 2), (10, 8), (90, 8), (90, 2))
    for one in (hole, hole[::-1]):
        assert default_spacing([STRIP[::-1], one]) == pytest.approx(520 / 392 / 2)
    # At least 50 and at most 5000 points.
    assert default_spacing([ring((0, 0), (9, 0), (9, 9), (0, 9))]) == 36 / 50
    thin = ring((0, 0), (5000, 0), (5000, 0.01), (0, 0.01))
    assert default_spacing([thin]) == pytest.approx(10_000.02 / 5000)


def approx_places(places: list[tuple[float, float]]) -> Any:
    return [pytest.approx(place) for place in places]


def test_inside() -> None:
    hole = ring((40, 2), (40, 8), (60, 8), (60, 2))
    places = np.array([[5, 5], [50, 5], [50, 1], [50, 11], [-1, 5]], float)
    assert _inside(places, [STRIP, hole]).tolist() == [True, False, True, False, False]


def test_longest_way() -> None:
    """The longest way through a tree with one piece that is not connected."""
    places = np.array([[0, 0], [5, 0], [5, 4], [5, -7], [50, 50], [50, 51]], float)
    pairs = np.array([[0, 1], [1, 2], [3, 1], [4, 5]])
    assert sorted(longest_way(places, pairs)[[0, -1]].tolist()) == [0, 3]
    assert longest_way(places, pairs)[1:-1].tolist() == [1]


# --- the tool


@pytest.mark.integration
def test_one_line_for_each_part(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "POLYGON Z ((0 0 7,100 0 7,100 10 7,0 10 7,0 0 7))",
        "MULTIPOLYGON(((0 50,100 50,100 60,0 60,0 50)),((0 80,50 80,50 84,0 84,0 80)))",
        "POLYGON((0 0,0 0,0 0,0 0))",
    )
    result = tools.polygon_centerlines(layer, context=context)
    columns = (
        "fid, name, centerline_length, ST_NumGeometries(geom), ST_NDims(geom),"
        " ST_YMin(geom), ST_YMax(geom)"
    )
    assert read_rows(workspace, result, columns) == approx(
        [(1, "f1", 100, 1, 2, 5, 5), (2, "f2", 150, 2, 2, 55, 82)]
    )
    assert result.geom_type == "MultiLineString"


@pytest.mark.integration
def test_settings(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A T has a side arm, which only the network of all branches shows."""
    layer = make_vector("POLYGON((0 0,100 0,100 10,55 10,55 60,45 60,45 10,0 10,0 0))")

    def lines(**settings: Any) -> tuple[Any, ...]:
        result = tools.polygon_centerlines(layer, context=context, **settings)
        columns = (
            "ST_Length(geom), ST_NumGeometries(geom), ST_NPoints(geom),"
            " ST_Distance(geom, 'SRID=3765;POINT(50 50)'::geometry)"
        )
        [row] = read_rows(workspace, result, columns)
        return row

    one, short = lines(spacing=1), lines(spacing=1, extend=False)
    assert one[0] == pytest.approx(105, abs=3)  # up the arm and to one side
    assert one[0] - short[0] == pytest.approx(10, abs=1.5)
    assert one[1] == 1
    branches = lines(spacing=1, lines="all branches")
    # 90 along the back, 50 up the arm and into six corners
    assert branches[0] == pytest.approx(90 + 50 + 6 * math.sqrt(50), abs=6)
    assert branches[1] > 6
    assert branches[3] < 0.1
    assert lines(spacing=5)[2] < one[2] / 2


@pytest.mark.integration
def test_ring(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """All branches of a ring are a circle in its middle."""
    disc = tools.buffer(
        make_vector("POINT(0 0)"), distance=50, segments=60, context=context
    )
    inner = tools.buffer(
        make_vector("POINT(0 0)"), distance=40, segments=60, context=context
    )
    layer = tools.difference(disc, inner, context=context)
    result = tools.polygon_centerlines(layer, lines="all branches", context=context)
    [(far, near, size)] = read_rows(
        workspace,
        result,
        "ST_MaxDistance(ST_GeometryN(geom, 1), 'SRID=3765;POINT(0 0)'::geometry),"
        " ST_Distance(geom, 'SRID=3765;POINT(0 0)'::geometry), ST_Length(geom)",
    )
    assert (far, near) == pytest.approx((45, 45), abs=0.1)
    assert size == pytest.approx(math.tau * 45, rel=0.01)


@pytest.mark.integration
@pytest.mark.parametrize("srid", [4326, 3857])
def test_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    flat = make_vector(
        "POLYGON((500000 5000000,500300 5000000,500300 5000020,500000 5000020,"
        "500000 5000000))"
    )
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    result = tools.polygon_centerlines(layer, context=context)
    [(found, real)] = read_rows(
        workspace,
        result,
        "centerline_length, ST_Length(ST_Transform(geom, 4326)::geography)",
    )
    assert (found, real) == pytest.approx((300, 300), rel=1e-3)


@pytest.mark.integration
def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    with pytest.raises(ToolError, match="expected polygons"):
        tools.polygon_centerlines(make_vector("LINESTRING(0 0,1 1)"), context=context)
    strip = make_vector("POLYGON((0 0,100 0,100 10,0 10,0 0))")
    with pytest.raises(ToolError, match=r"needs a spacing of at least 0\.0044 m"):
        tools.polygon_centerlines(strip, spacing=0.001, context=context)
