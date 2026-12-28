"""Integration: tools that merge, cut and build polygons."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]


def approx(rows: Rows) -> list[Any]:
    """Allow small differences in the numbers of rows."""
    return [pytest.approx(row, abs=1e-6, rel=1e-6) for row in rows]


SQUARE = "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0))"
WITH_HOLE = "POLYGON((0 0,0 100,100 100,100 0,0 0),(10 10,30 10,30 30,10 30,10 10))"
ANGLE = "POLYGON((0 0, 100 0, 100 10, 10 10, 10 100, 0 100, 0 0))"
OUTER = "LINESTRING(0 0, 0 100, 100 100, 100 0, 0 0)"
INNER = "LINESTRING(10 10, 10 90, 90 90, 90 10, 10 10)"
ISLAND = "LINESTRING(40 40, 40 60, 60 60, 60 40, 40 40)"
FRAME = [
    "LINESTRING(0 -5, 0 15)",
    "LINESTRING(10 -5, 10 15)",
    "LINESTRING(-5 0, 15 0)",
    "LINESTRING(-5 10, 15 10)",
]
CORNERS = ["POINT(0 0)", "POINT(100 0)", "POINT(100 100)", "POINT(0 100)"]
AREA = "ST_Area(geom)"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "dissolve",
            [SQUARE, "POLYGON((100 0, 200 0, 200 100, 100 100, 100 0))"],
            {},
            f"count, {AREA}, ST_Perimeter(geom)",
            [(2, 20_000, 600)],
        ),
        (
            "dissolve",
            [SQUARE, ANGLE],
            {"field": "name"},
            f"name, count, {AREA}",
            [("f1", 1, 10_000), ("f2", 1, 1900)],
        ),
        (
            "fast_dissolve_of_touching_parts",
            [
                "MULTIPOLYGON(((0 0, 9 0, 9 5, 0 5, 0 0)),"
                " ((4 0, 12 0, 12 5, 4 5, 4 0)))"
            ],
            {},
            f"fid, {AREA}, ST_NumGeometries(geom)",
            [(1, 60, 1)],
        ),
        (
            "lines_to_polygons",
            ["LINESTRING(0 0, 100 0, 100 50)", "LINESTRING(0 0, 9 9)", OUTER],
            {},
            f"fid, name, {AREA}",
            [(1, "f1", 2500), (3, "f3", 10_000)],
        ),
        (
            "lines_to_polygons",
            ["MULTILINESTRING((0 0,0 100,100 100,100 0),(10 10,10 30,30 30,30 10))"],
            {},
            f"{AREA}, ST_NRings(geom)",
            [(9600, 2)],
        ),
        ("polygonize", FRAME, {}, AREA, [(100,)]),
        ("build_areas", [OUTER, INNER], {}, f"count, {AREA}", [(2, 3600)]),
        ("build_areas", FRAME, {}, AREA, [(100,)]),
        (
            "polygons_to_lines",
            [WITH_HOLE],
            {},
            "fid, ST_Length(geom), ST_NumGeometries(geom)",
            [(1, 480, 2)],
        ),
        ("fill_holes", [WITH_HOLE], {}, f"fid, {AREA}", [(1, 10_000)]),
        ("fill_holes", [WITH_HOLE], {"maximum_area": 399}, f"fid, {AREA}", [(1, 9600)]),
        (
            "fill_holes",
            [WITH_HOLE],
            {"maximum_area": 400},
            f"fid, {AREA}",
            [(1, 10_000)],
        ),
        (
            "extract_holes",
            [SQUARE, WITH_HOLE],
            {},
            f"name, part, hole, {AREA}",
            [("f2", 1, 1, 400)],
        ),
        (
            "keep_n_biggest_parts",
            [
                "MULTIPOLYGON(((0 0, 1 0, 1 1, 0 1, 0 0)), ((5 0, 9 0, 9 4, 5 4, 5 0)),"
                " ((20 0, 22 0, 22 2, 20 2, 20 0)))"
            ],
            {"parts": 2},
            f"fid, {AREA}, ST_NumGeometries(geom)",
            [(1, 20, 2)],
        ),
        (
            "force_counter_clockwise_outer_rings",
            [SQUARE, ANGLE],
            {},
            "fid, ST_IsPolygonCCW(geom)",
            [(1, True), (2, True)],
        ),
        (
            "force_clockwise_outer_rings",
            [SQUARE, ANGLE],
            {},
            "fid, ST_IsPolygonCW(geom)",
            [(1, True), (2, True)],
        ),
        # the box is 10 metres larger on each side
        (
            "voronoi_polygons",
            CORNERS,
            {},
            f"fid, name, {AREA}",
            [(1, "f1", 3600), (2, "f2", 3600), (3, "f3", 3600), (4, "f4", 3600)],
        ),
    ],
)
def test_values(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shapes: list[str],
    settings: dict[str, Any],
    columns: str,
    expected: Rows,
) -> None:
    result = tools[tool](make_vector(*shapes), context=context, **settings)
    assert read_rows(workspace, result, columns) == approx(expected)


def test_dissolve_into_separate_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, "POLYGON((200 0, 210 0, 210 10, 200 10, 200 0))")
    result = tools.dissolve(layer, separate_parts=True, context=context)
    rows = sorted(read_rows(workspace, result, f"count, {AREA}"))
    assert rows == approx([(2, 100), (2, 10_000)])


def test_island_in_a_hole(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(OUTER, INNER, ISLAND)
    areas = tools.build_areas(layer, context=context)
    assert sum(a for (a,) in read_rows(workspace, areas, AREA)) == pytest.approx(4000)
    faces = tools.polygonize(layer, context=context)
    assert sorted(a for (a,) in read_rows(workspace, faces, AREA)) == pytest.approx(
        [400, 3600, 6000]
    )


def test_part_in_a_filled_hole(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "MULTIPOLYGON(((0 0, 9 0, 9 9, 0 9, 0 0), (2 2, 2 7, 7 7, 7 2, 2 2)),"
        " ((4 4, 5 4, 5 5, 4 5, 4 4)))"
    )
    result = tools.fill_holes(layer, context=context)
    columns = f"{AREA}, ST_NumGeometries(geom), ST_IsValid(geom)"
    assert read_rows(workspace, result, columns) == approx([(81, 1, True)])


def test_pieces_cover_the_polygon(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    circle = [
        f"{100 * math.cos(math.radians(a))} {100 * math.sin(math.radians(a))}"
        for a in (*range(360), 0)
    ]
    layer = make_vector(f"POLYGON(({', '.join(circle)}))")
    pieces = tools.subdivide(layer, vertices=50, context=context)
    rows = read_rows(workspace, pieces, f"name, ST_NPoints(geom), {AREA}")
    assert len(rows) > 7
    assert {name for name, _, _ in rows} == {"f1"}
    assert max(count for _, count, _ in rows) <= 50
    whole = 180 * 100**2 * math.sin(math.radians(1))
    assert sum(area for _, _, area in rows) == pytest.approx(whole)


@pytest.mark.parametrize(
    ("shape", "count", "area"), [(ANGLE, 4, 1900), (WITH_HOLE, 8, 9600)]
)
def test_triangulate(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    count: int,
    area: float,
) -> None:
    result = tools.triangulate_polygons(make_vector(shape), context=context)
    rows = read_rows(workspace, result, f"triangle, ST_NPoints(geom), {AREA}")
    assert [r[0] for r in rows] == list(range(1, count + 1))
    assert {r[1] for r in rows} == {4}
    assert sum(r[2] for r in rows) == pytest.approx(area)


def test_delaunay_and_voronoi_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*CORNERS)
    triangles = tools.delaunay_triangulation(layer, context=context)
    assert read_rows(workspace, triangles, AREA) == approx([(5000,), (5000,)])
    lines = tools.voronoi_lines(layer, context=context)
    rows = read_rows(workspace, lines, "ST_Length(geom)")
    assert sum(length for (length,) in rows) == pytest.approx(240)


def test_points_on_the_same_place(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(100 0)", "POINT(0 0)")
    result = tools.voronoi_polygons(layer, context=context)
    assert sorted(read_rows(workspace, result, "name")) == [("f1",), ("f2",)]
    with pytest.raises(ToolError, match="two points"):
        tools.voronoi_polygons(make_vector("POINT(0 0)"), context=context)


@pytest.mark.parametrize(
    ("neighbour", "expected"),
    [
        ("longest shared border", [("f1", 10_100), ("f3", 5000)]),
        ("largest area", [("f1", 10_100), ("f3", 5000)]),
        ("smallest area", [("f1", 10_000), ("f3", 5100)]),
    ],
)
def test_eliminate(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    neighbour: str,
    expected: Rows,
) -> None:
    layer = make_vector(
        SQUARE,
        "POLYGON((100 0, 101 0, 101 100, 100 100, 100 0))",
        "POLYGON((101 0, 201 0, 201 50, 101 50, 101 0))",
    )
    result = tools.eliminate_small_polygons(
        layer, area=200, neighbour=neighbour, context=context
    )
    assert read_rows(workspace, result, f"name, {AREA}") == approx(expected)


def test_eliminate_in_rounds(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        SQUARE,
        "POLYGON((100 0, 101 0, 101 100, 100 100, 100 0))",
        "POLYGON((101 0, 102 0, 102 100, 101 100, 101 0))",  # next to a sliver only
        "POLYGON((500 0, 501 0, 501 1, 500 1, 500 0))",  # alone
    )
    result = tools.eliminate_small_polygons(layer, area=200, context=context)
    assert read_rows(workspace, result, f"fid, name, {AREA}") == approx(
        [(1, "f1", 10_200), (4, "f4", 1)]
    )
    assert [e.message for e in context.entries if e.level == "warning"] == [
        "1 small polygons have no large neighbour"
    ]
