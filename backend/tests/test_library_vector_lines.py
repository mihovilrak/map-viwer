"""Integration: tools that join, cut and create lines."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]


BENT = "LINESTRING(0 0, 100 0, 100 50)"
TWO_PARTS = "MULTILINESTRING((0 10, 30 10), (40 10, 60 10))"
LENGTH = "ST_Length(geom)"
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"
START = "ST_X(ST_StartPoint(ST_GeometryN(geom, 1)))"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "explode_lines",
            [BENT, TWO_PARTS],
            {},
            f"name, part, segment, {LENGTH}",
            [("f1", 1, 1, 100), ("f1", 1, 2, 50), ("f2", 1, 1, 30), ("f2", 2, 1, 20)],
        ),
        (
            "extend_lines",
            ["LINESTRING(0 0, 100 0)"],
            {"start": 10, "end": 5},
            f"fid, {BOX}",
            [(1, -10, 0, 105, 0)],
        ),
        (
            "line_substring",
            [BENT, TWO_PARTS],
            {"start": 25, "end": 120},
            f"fid, {BOX}",
            [(1, 25, 0, 100, 20), (2, 25, 10, 30, 10)],
        ),
        (
            "line_substring",
            [BENT],
            {"start": 50, "unit": "percent"},
            f"{LENGTH}, {START}",
            [(75, 75)],
        ),
        (
            "split_lines_by_maximum_length",
            [BENT, "LINESTRING(0 0, 9 0)"],
            {"length": 60},
            f"name, piece, {LENGTH}",
            [("f1", 1, 60), ("f1", 2, 60), ("f1", 3, 30), ("f2", 1, 9)],
        ),
        (
            "split_lines_by_maximum_length",
            [BENT],
            {"length": 60, "equal": True},
            f"piece, {LENGTH}",
            [(1, 50), (2, 50), (3, 50)],
        ),
        (
            "split_lines_by_maximum_length",
            [BENT],
            {"length": 50},
            LENGTH,
            [(50,), (50,), (50,)],
        ),
        (
            "node_lines",
            ["LINESTRING(0 0, 10 0)", "LINESTRING(5 -5, 5 5)"],
            {},
            f"count, {LENGTH}",
            [(2, 5)] * 4,
        ),
        (
            "points_to_path",
            ["POINT(0 0)", "MULTIPOINT((3 4), (3 10))"],
            {},
            f"points, {LENGTH}, {START}",
            [(3, 11, 0)],
        ),
        (
            "points_to_path",
            ["POINT(0 0)", "POINT(3 0)", "POINT(3 4)"],
            {"close": True, "order_field": "value"},
            f"points, {LENGTH}",
            [(3, 12)],
        ),
        (
            "points_to_path",
            ["POINT(0 0)", "MULTIPOINT((3 4), (3 10))"],
            {"group_field": "name"},
            f"name, points, {LENGTH}",
            [("f2", 2, 6)],
        ),
        (
            "transects",
            ["LINESTRING(0 0, 100 0)"],
            {"spacing": 60, "length": 20, "end": True},
            f"distance, {BOX}, ST_Y(ST_StartPoint(ST_GeometryN(geom, 1)))",
            [
                (0, 0, -20, 0, 20, 20),
                (60, 60, -20, 60, 20, 20),
                (100, 100, -20, 100, 20, 20),
            ],
        ),
        (
            "transects",
            ["LINESTRING(0 0, 100 0)"],
            {"spacing": 200, "length": 20, "side": "right"},
            BOX,
            [(0, -20, 0, 0)],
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


def test_merge_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 5 0)", "LINESTRING(5 0, 9 0)", "LINESTRING(0 9, 3 9)"
    )
    merged = tools.merge_lines(layer, context=context)
    rows = sorted(read_rows(workspace, merged, f"count, {LENGTH}"))
    assert rows == approx([(3, 3), (3, 9)])
    apart = tools.merge_lines(layer, field="name", context=context)
    assert len(read_rows(workspace, apart, "name")) == 3


def test_direction_of_merged_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(0 0, 5 0)", "LINESTRING(9 0, 5 0)")
    merged = tools.merge_lines(layer, context=context)
    assert read_rows(workspace, merged, LENGTH) == [(9.0,)]
    kept = tools.merge_lines(layer, keep_direction=True, context=context)
    assert len(read_rows(workspace, kept, "fid")) == 2


def test_split_at_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    lines = make_vector(BENT, TWO_PARTS)
    points = make_vector(
        "MULTIPOINT((50 0.5), (100 25))",  # one is beside the line
        "POINT(0 0)",  # an end
        "POINT(20 500)",  # too far away
        "POINT(45 10)",
        "POINT(45 11)",  # cuts at the same place
    )
    result = tools.split_lines_at_points(lines, points, context=context)
    assert read_rows(workspace, result, f"name, part, piece, {LENGTH}") == approx(
        [
            ("f1", 1, 1, 50),
            ("f1", 1, 2, 75),
            ("f1", 1, 3, 25),
            ("f2", 1, 1, 30),
            ("f2", 2, 1, 5),
            ("f2", 2, 2, 15),
        ]
    )


def test_split_at_points_in_another_system(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    lines = make_vector("LINESTRING(16 45, 16.01 45)", srid=4326)
    place = make_vector("POINT(16.005 45)", srid=4326)
    points = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, 3765) AS geom FROM {} AS a").format(
            workspace.relation(place)
        ),
        srid=3765,
    )
    result = tools.split_lines_at_points(lines, points, context=context)
    assert result.srid == 4326
    assert read_rows(workspace, result, BOX) == approx(
        [(16, 45, 16.005, 45), (16.005, 45, 16.01, 45)]
    )


def test_shared_paths(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.shared_paths(
        make_vector("LINESTRING(0 0, 10 0)", "LINESTRING(0 5, 10 5)"),
        make_vector("LINESTRING(8 0, 5 0, 5 9)"),
        context=context,
    )
    assert read_rows(workspace, result, f"name, overlay_name, {BOX}") == approx(
        [("f1", "f1", 5, 0, 8, 0)]
    )


def test_geodesic_line(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(0 50, 40 50)", srid=4326)
    result = tools.geodesic_line(layer, interval=100_000, context=context)
    [(count, north, west, east)] = read_rows(
        workspace,
        result,
        "ST_NPoints(geom), ST_YMax(geom), ST_XMin(geom), ST_XMax(geom)",
    )
    assert count > 28
    assert 51 < north < 53
    assert (west, east) == pytest.approx((0, 40))


def test_connect_points_by_table(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    points = make_vector("POINT(0 0)", "POINT(3 4)")
    connections = workspace.create_table(
        sql.SQL(
            "SELECT * FROM (VALUES (1, 'f1', 'f2'), (2, 'f2', 'f9')) AS v(fid, a, b)"
        )
    )
    result = tools.connect_points_by_table(
        points,
        connections,
        point_id="name",
        from_field="a",
        to_field="b",
        context=context,
    )
    assert read_rows(workspace, result, f"fid, a, b, {LENGTH}") == [
        (1, "f1", "f2", 5.0)
    ]


def test_wrong_settings(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(BENT)
    with pytest.raises(ToolError, match="greater than the start"):
        tools.line_substring(layer, start=5, end=5, context=context)
    with pytest.raises(ToolError, match="at most 100"):
        tools.line_substring(layer, end=120, unit="percent", context=context)
    with pytest.raises(ToolError, match="no field"):
        tools.merge_lines(layer, field="missing", context=context)


def test_shared_paths_of_lines_with_heights(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.shared_paths(
        make_vector("LINESTRING Z (0 0 1, 10 0 5)"),
        make_vector("LINESTRING(8 0, 5 0, 5 9)"),
        context=context,
    )
    assert read_rows(workspace, result, BOX) == approx([(5, 0, 8, 0)])
