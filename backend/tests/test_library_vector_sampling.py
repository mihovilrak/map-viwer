"""Integration: tools that make sample points."""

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


SQUARE = "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0))"
ANGLE = "POLYGON((0 0, 100 0, 100 10, 10 10, 10 100, 0 100, 0 0))"
TWO_PARTS = "MULTILINESTRING((0 10, 30 10), (40 10, 60 10))"
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "regular_points",
            [SQUARE],
            {"spacing": 100},
            f'"column", "row", {XY}',
            [(1, 1, 0, 0), (2, 1, 100, 0), (1, 2, 0, 100), (2, 2, 100, 100)],
        ),
        (
            "regular_points",
            [SQUARE],
            {"spacing": 60, "inset": 20},
            XY,
            [(20, 20), (80, 20), (20, 80), (80, 80)],
        ),
        (
            "regular_points",
            [ANGLE],
            {"spacing": 100, "only_at_features": True},
            XY,
            [(0, 0), (100, 0), (0, 100)],
        ),
        (
            "regular_points_in_polygons",
            [
                "POLYGON((0 0, 25 0, 25 15, 0 15, 0 0))",
                "POLYGON((25 0, 35 0, 35 15, 25 15, 25 0))",
            ],
            {"spacing": 10},
            f"name, {XY}",
            [("f1", 10, 10), ("f1", 20, 10), ("f2", 30, 10)],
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


def points(ws: Workspace, layer: Vector) -> Rows:
    return read_rows(ws, layer, XY)


@pytest.mark.parametrize(
    ("tool", "shape", "settings"),
    [
        ("random_points_in_polygons", SQUARE, {"count": 20}),
        ("random_points_in_extent", SQUARE, {"count": 20}),
        ("random_points_along_lines", "LINESTRING(0 0, 99 0)", {"count": 20}),
        (
            "dot_density",
            SQUARE,
            {"amount_field": "value", "amount_per_dot": 0.05},
        ),
    ],
)
def test_random_points(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    settings: dict[str, Any],
) -> None:
    layer = make_vector(shape)
    first, again, other = (
        points(workspace, tools[tool](layer, seed=seed, context=context, **settings))
        for seed in (5, 5, 6)
    )
    assert len(first) == len(other) == 20
    assert len(set(first)) == 20
    assert all(0 <= x <= 100 and 0 <= y <= 100 for x, y in first)
    assert first == again
    assert first != other
    unseeded = tools[tool](layer, context=context, **settings)
    assert len(points(workspace, unseeded)) == 20


def test_points_lie_in_their_polygon(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(ANGLE, "POLYGON((200 0, 300 0, 300 100, 200 100, 200 0))")
    result = tools.random_points_in_polygons(
        layer, count_field="value", seed=1, context=context
    )
    rows = read_rows(workspace, result, f"name, {XY}")
    assert [name for name, _, _ in rows] == ["f1", "f2", "f2"]
    [(_, x, y), *others] = rows
    assert x <= 10 or y <= 10
    assert all(200 <= x <= 300 for _, x, _ in others)


def test_points_per_square_kilometre(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POLYGON((0 0, 2000 0, 2000 1000, 0 1000, 0 0))")
    result = tools.random_points_in_polygons(
        layer, count=3, per="square kilometre", context=context
    )
    assert len(points(workspace, result)) == 6


def test_random_points_on_all_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.random_points_along_lines(
        make_vector(TWO_PARTS), count=200, seed=3, context=context
    )
    rows = read_rows(workspace, result, f"distance, {XY}")
    assert len(rows) == 200
    for distance, x, y in rows:
        expected = distance if distance <= 30 else distance + 10
        assert (x, y) == pytest.approx((expected, 10))
    # 60 percent of the length is in the first part
    assert 95 <= sum(x <= 30 for _, x, _ in rows) <= 145


def test_too_many_points(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(SQUARE)
    with pytest.raises(ToolError, match="at most 1,000,000"):
        tools.random_points_in_polygons(layer, count=2e6, context=context)
    with pytest.raises(ToolError, match="at most 1,000,000"):
        tools.regular_points(layer, spacing=0.05, context=context)
