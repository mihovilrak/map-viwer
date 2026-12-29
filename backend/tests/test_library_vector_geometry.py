"""Integration: tools that make outlines of features."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]


SQUARE = "POLYGON((0 0, 100 0, 100 100, 0 100, 0 0))"
WITH_HOLE = "POLYGON((0 0,100 0,100 100,0 100,0 0),(10 10,10 30,30 30,30 10,10 10))"
ANGLE = "POLYGON((0 0, 100 0, 100 10, 10 10, 10 100, 0 100, 0 0))"
DIAMOND = "POLYGON((50 0, 100 50, 50 100, 0 50, 50 0))"
CORNERS = ["POINT(0 0)", "POINT(100 0)", "POINT(100 100)", "POINT(0 100)"]
CIRCLE = 3.1214451522580524  # area of a polygon with 4 x 8 corners and radius 1
AREA = "ST_Area(geom)"
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "variable_buffer_by_field",
            ["POINT(0 0)", "POINT(100 0)"],
            {"distance_field": "value", "factor": 10.0},
            f"fid, name, {AREA}",
            [(1, "f1", 100 * CIRCLE), (2, "f2", 400 * CIRCLE)],
        ),
        (
            "multi_ring_buffer",
            ["POINT(0 0)"],
            {"distances": "200, 100"},
            f"distance, {AREA}",
            [(100, 10_000 * CIRCLE), (200, 30_000 * CIRCLE)],
        ),
        (
            "multi_ring_buffer",
            ["POINT(0 0)", "POINT(50 0)"],
            {"distances": "100, 200", "rings": False, "dissolve": False},
            f"name, distance, {AREA}",
            [
                ("f1", 100, 10_000 * CIRCLE),
                ("f1", 200, 40_000 * CIRCLE),
                ("f2", 100, 10_000 * CIRCLE),
                ("f2", 200, 40_000 * CIRCLE),
            ],
        ),
        (
            "single_sided_buffer",
            ["LINESTRING(0 0, 100 0)"],
            {"distance": 10},
            f"fid, {BOX}, {AREA}",
            [(1, 0, 0, 100, 10, 1000)],
        ),
        (
            "single_sided_buffer",
            ["MULTILINESTRING((0 0, 100 0), (0 50, 100 50))"],
            {"distance": 10, "side": "right"},
            f"{BOX}, {AREA}, ST_NumGeometries(geom)",
            [(0, -10, 100, 50, 2000, 2)],
        ),
        # 30 triangles of 3 degrees
        (
            "wedge_buffer",
            ["POINT(0 0)"],
            {"azimuth": 90, "width": 90, "radius": 100},
            f"fid, ST_XMin(geom), ST_XMax(geom), {AREA}",
            [(1, 0, 100, 7850.393436)],
        ),
        (
            "wedge_buffer",
            ["POINT(0 0)", "POINT(500 0)"],
            {"width": 90, "radius": 100, "inner_radius": 50, "azimuth_field": "value"},
            AREA,
            [(5887.795077,), (5887.795077,)],
        ),
        (
            "convex_hull",
            [ANGLE, "POINT(0 0)", "LINESTRING(0 0, 5 5)"],
            {},
            f"fid, name, {AREA}",
            [(1, "f1", 5950)],
        ),
        ("convex_hull_of_layer", CORNERS, {}, f"count, {AREA}", [(4, 10_000)]),
        (
            "convex_hull_of_layer",
            [SQUARE, ANGLE],
            {"field": "name"},
            f"name, count, {AREA}",
            [("f1", 1, 10_000), ("f2", 1, 5950)],
        ),
        ("concave_hull", [ANGLE], {"convexity": 1}, AREA, [(5950,)]),
        (
            "concave_hull_of_layer",
            CORNERS,
            {"convexity": 1},
            f"count, {AREA}",
            [(4, 10_000)],
        ),
        (
            "bounding_boxes",
            ["POLYGON((0 0, 100 0, 0 50, 0 0))", "POINT(1 1)"],
            {},
            f"fid, {AREA}",
            [(1, 5000)],
        ),
        ("oriented_minimum_bounding_box", [DIAMOND], {}, AREA, [(5000,)]),
        (
            "simplified_polygon_hull",
            [ANGLE],
            {"vertices": 1},
            f"fid, {AREA}",
            [(1, 1900)],
        ),
        (
            "layer_extent",
            ["POINT(0 0)", "POINT(100 50)"],
            {},
            f"count, {AREA}, ST_SRID(geom)",
            [(2, 5000, 3765)],
        ),
        (
            "boundary",
            [WITH_HOLE, "POLYGON((0 0, 3 0, 3 4, 0 0))"],
            {},
            "fid, ST_Length(geom)",
            [(1, 480), (2, 12)],
        ),
        (
            "boundary",
            ["LINESTRING(0 0, 5 5, 9 0)", "LINESTRING(0 0, 5 5, 9 0, 0 0)"],
            {},
            "fid, ST_NumGeometries(geom), ST_XMax(geom)",
            [(1, 2, 9)],
        ),
        (
            "exterior_ring",
            [WITH_HOLE],
            {},
            "fid, ST_Length(geom), GeometryType(geom)",
            [(1, 400, "MULTILINESTRING")],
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


def test_enclosing_circle(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(0 0, 100 0)", "POINT(5 5)")
    result = tools.minimum_enclosing_circle(layer, context=context)
    [(fid, radius, area)] = read_rows(workspace, result, f"fid, radius, {AREA}")
    assert (fid, radius) == (1, pytest.approx(50))
    # 32 corners, with the sides touching the circle from outside.
    assert area == pytest.approx(2500 * 32 * math.tan(math.pi / 32), rel=1e-3)


def test_inscribed_and_empty_circles(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    middle = "radius, ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom))"
    inside = tools.maximum_inscribed_circle(make_vector(SQUARE), context=context)
    [row] = read_rows(workspace, inside, middle)
    assert row == pytest.approx((50, 50, 50), abs=0.5)
    between = tools.largest_empty_circle(make_vector(*CORNERS), context=context)
    [row] = read_rows(workspace, between, middle)
    assert row == pytest.approx((70.71, 50, 50), abs=0.5)


@pytest.mark.parametrize(
    ("tool", "settings", "low", "high"),
    [
        ("concave_hull", {"convexity": 0}, 1900, 5950),
        ("simplified_polygon_hull", {"vertices": 0.5}, 1900, 5950),
        ("simplified_polygon_hull", {"vertices": 0.5, "side": "inside"}, 0, 1900),
    ],
)
def test_hulls_lie_on_the_right_side(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    low: float,
    high: float,
) -> None:
    result = tools[tool](make_vector(ANGLE), context=context, **settings)
    [(area,)] = read_rows(workspace, result, AREA)
    assert low - 1e-6 <= area <= high + 1e-6


def test_metres_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(16 45)", srid=4326)
    wedge = tools.wedge_buffer(layer, azimuth=0, width=90, radius=1000, context=context)
    ring = tools.multi_ring_buffer(layer, distances="1000", context=context)
    ground = "ST_Area(geom::geography)"
    [(area,)] = read_rows(workspace, wedge, ground)
    assert area == pytest.approx(785_039, rel=1e-3)
    [(area,)] = read_rows(workspace, ring, ground)
    assert area == pytest.approx(1e6 * CIRCLE, rel=2e-3)


def test_wrong_settings(make_vector: MakeVector, context: RunContext) -> None:
    points = make_vector("POINT(0 0)")
    with pytest.raises(ToolError, match="not a line layer"):
        tools.single_sided_buffer(points, distance=5, context=context)
    with pytest.raises(ToolError, match="above zero"):
        tools.multi_ring_buffer(points, distances="0, 10", context=context)
    with pytest.raises(ToolError, match="separated by commas"):
        tools.multi_ring_buffer(points, distances="near", context=context)
    with pytest.raises(ToolError, match="does not hold dates"):
        tools.build_tracks_from_points(points, time_field="name", context=context)


def test_single_sided_buffer_of_lines_with_heights(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING Z (0 0 1, 100 0 2)")
    result = tools.single_sided_buffer(layer, distance=5, context=context)
    assert read_rows(workspace, result, "ST_Area(geom), ST_NDims(geom)") == approx(
        [(500, 2)]
    )


def test_wedges_of_points_with_an_empty_part(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("MULTIPOINT(0 0, EMPTY, 1000 0)")
    result = tools.wedge_buffer(layer, radius=10, width=90, context=context)
    [(parts, area)] = read_rows(
        workspace, result, "ST_NumGeometries(geom), ST_Area(geom)"
    )
    assert parts == 2
    assert area == pytest.approx(2 * 25 * math.pi, rel=0.001)
