"""Integration: tools that make points from features."""

from __future__ import annotations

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


ANGLE = "POLYGON((0 0, 100 0, 100 10, 10 10, 10 100, 0 100, 0 0))"
SQUARE = "POLYGON((0 0, 100 0, 100 100, 0 100, 0 0))"
BENT = "LINESTRING(0 0, 100 0, 100 50)"
TWO_PARTS = "MULTILINESTRING((0 10, 30 10), (40 10, 60 10))"
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        ("centroids", [SQUARE], {}, f"fid, name, {XY}", [(1, "f1", 50, 50)]),
        (
            "extract_vertices",
            ["POLYGON((0 0,9 0,9 9,0 0),(5 1,8 1,8 4,5 1))"],
            {},
            f"name, part, ring, vertex, {XY}",
            [
                ("f1", 1, 1, 1, 0, 0),
                ("f1", 1, 1, 2, 9, 0),
                ("f1", 1, 1, 3, 9, 9),
                ("f1", 1, 1, 4, 0, 0),
                ("f1", 1, 2, 1, 5, 1),
                ("f1", 1, 2, 2, 8, 1),
                ("f1", 1, 2, 3, 8, 4),
                ("f1", 1, 2, 4, 5, 1),
            ],
        ),
        (
            "extract_vertices",
            [TWO_PARTS, "POINT(7 7)"],
            {},
            f"part, ring, vertex, {XY}",
            [
                (1, None, 1, 0, 10),
                (1, None, 2, 30, 10),
                (2, None, 1, 40, 10),
                (2, None, 2, 60, 10),
                (1, None, 1, 7, 7),
            ],
        ),
        (
            "extract_specific_vertices",
            [BENT, SQUARE],
            {"vertices": "2, -1, 9"},
            f"name, vertex, {XY}",
            [
                ("f1", 2, 100, 0),
                ("f1", -1, 100, 50),
                ("f2", 2, 100, 0),
                ("f2", -1, 0, 0),
            ],
        ),
        ("start_points", [BENT], {}, f"fid, name, {XY}", [(1, "f1", 0, 0)]),
        ("start_points", [TWO_PARTS], {}, XY, [(0, 10), (40, 10)]),
        ("end_points", [BENT, TWO_PARTS], {}, XY, [(100, 50), (30, 10), (60, 10)]),
        (
            "points_along_lines",
            [BENT],
            {"spacing": 40},
            f"distance, {XY}",
            [(0, 0, 0), (40, 40, 0), (80, 80, 0), (120, 100, 20)],
        ),
        (
            "points_along_lines",
            [BENT, TWO_PARTS],
            {"spacing": 70, "offset": 10, "end": True},
            f"part, distance, {XY}",
            [
                (1, 10, 10, 0),
                (1, 80, 80, 0),
                (1, 150, 100, 50),
                (1, 10, 10, 10),
                (1, 30, 30, 10),
                (2, 10, 50, 10),
                (2, 20, 60, 10),
            ],
        ),
        (
            "interpolate_point_on_line",
            [BENT],
            {},
            f"fid, distance, {XY}",
            [(1, 75, 75, 0)],
        ),
        (
            "interpolate_point_on_line",
            [BENT, TWO_PARTS],
            {"position": 25, "unit": "metres"},
            f"name, part, {XY}",
            [("f1", 1, 25, 0), ("f2", 1, 25, 10)],
        ),
        (
            "segment_midpoints",
            [BENT, "POLYGON((0 0, 6 0, 6 8, 0 0))", "POINT(1 1)"],
            {},
            f"length, {XY}",
            [(100, 50, 0), (50, 100, 25), (6, 3, 0), (8, 6, 4), (10, 3, 4)],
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


def test_points_inside_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    inside = tools.point_on_surface(make_vector(ANGLE), context=context)
    [(x, y)] = read_rows(workspace, inside, XY)
    assert (0 <= x <= 100 and 0 <= y <= 10) or (0 <= x <= 10 and 0 <= y <= 100)
    pole = tools.pole_of_inaccessibility(make_vector(SQUARE), context=context)
    [row] = read_rows(workspace, pole, f"edge_distance, {XY}")
    assert row == pytest.approx((50, 50, 50), abs=0.5)


def test_geometric_median(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    corners = ("0 0", "100 0", "100 100", "0 100")
    layer = make_vector(*(f"POINT({c})" for c in corners))
    result = tools.geometric_median(layer, context=context)
    [row] = read_rows(workspace, result, f"count, {XY}")
    assert row == pytest.approx((4, 50, 50), abs=0.01)
    layer = make_vector(f"MULTIPOINT({', '.join(f'({c})' for c in corners)})")
    result = tools.geometric_median(layer, of="each feature", context=context)
    [row] = read_rows(workspace, result, f"fid, {XY}")
    assert row == pytest.approx((1, 50, 50), abs=0.01)


def test_spacing_is_in_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(16 45, 16.01 45)", srid=4326)  # about 788 m
    result = tools.points_along_lines(layer, spacing=100, context=context)
    steps = read_rows(
        workspace,
        result,
        "ST_Distance(geom::geography, lag(geom::geography) OVER (ORDER BY fid))",
    )
    assert len(steps) == 8
    assert [s for (s,) in steps[1:]] == pytest.approx([100] * 7, rel=1e-3)


def test_too_many_points(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("LINESTRING(0 0, 100000 0)")
    with pytest.raises(ToolError, match="at most 1,000,000"):
        tools.points_along_lines(layer, spacing=0.01, context=context)
