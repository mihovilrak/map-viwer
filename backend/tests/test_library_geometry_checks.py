"""Integration: tools that find mistakes in geometries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def box(x: int, y: int, width: int, height: int) -> str:
    """Rectangle as WKT."""
    right, top = x + width, y + height
    return f"POLYGON(({x} {y}, {right} {y}, {right} {top}, {x} {top}, {x} {y}))"


SQUARE = box(0, 0, 10, 10)
CENTRE = "ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom))"
# Four polygons around an empty square from (4, 4) to (6, 6).
RING = (box(0, 0, 10, 4), box(0, 6, 10, 4), box(0, 4, 4, 2), box(6, 4, 4, 2))


def near(value: float) -> Any:
    return pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize(
    ("tool", "params"),
    [
        ("check_validity", {}),
        ("check_self_intersections", {}),
        ("check_overlaps", {}),
        ("check_gaps", {}),
        ("check_duplicate_geometries", {}),
        ("check_duplicate_vertices", {}),
        ("check_sliver_polygons", {}),
        ("check_small_polygons", {"minimum_area": 1}),
        ("check_small_segments", {"minimum_length": 1}),
        ("check_holes", {}),
        ("check_empty_geometries", {}),
        ("check_polygon_coverage", {}),
    ],
)
def test_no_problems(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    params: dict[str, Any],
) -> None:
    layer = make_vector(SQUARE, box(10, 0, 5, 10))
    result = tools[tool](layer, context=context, **params)
    assert read_rows(workspace, result, "problem") == []
    assert "No problems found" in [entry.message for entry in context.entries]


def test_validity(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, "POLYGON((0 0, 10 10, 10 0, 0 10, 0 0))")
    result = tools.check_validity(layer, context=context)
    assert result.geom_type == "MultiPoint"
    assert read_rows(workspace, result, f"feature_id, problem, {CENTRE}") == [
        (2, "Self-intersection", near(5), near(5))
    ]


def test_self_intersections(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 10 0, 10 5, 5 5, 5 -5)",  # crosses itself at (5, 0)
        "LINESTRING(0 0, 4 0, 4 4, 0 4, 0 0)",  # closed
        "MULTILINESTRING((0 0, 5 0), (5 0, 9 0), (5 0, 5 9))",  # a junction
        "LINESTRING(0 0, 9 0, 9 5, 4 5, 4 0)",  # its end touches it at (4, 0)
    )
    result = tools.check_self_intersections(layer, context=context)
    rows = read_rows(workspace, result, f"feature_id, {CENTRE}")
    assert sorted(rows) == [(1, near(5), near(0)), (4, near(4), near(0))]


def test_self_intersection_of_a_ring(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POLYGON((0 0, 10 10, 10 0, 0 10, 0 0))")
    result = tools.check_self_intersections(layer, context=context)
    assert read_rows(workspace, result, CENTRE) == [(near(5), near(5))]


def test_overlaps(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, box(8, 0, 10, 10), box(17, 0, 5, 10))
    result = tools.check_overlaps(layer, context=context)
    columns = "feature_id, other_id, problem, area, ST_Area(geom)"
    assert sorted(read_rows(workspace, result, columns)) == [
        (1, 2, "Overlaps feature 2", near(20), near(20)),
        (2, 3, "Overlaps feature 3", near(10), near(10)),
    ]
    result = tools.check_overlaps(layer, minimum_area=15, context=context)
    assert read_rows(workspace, result, "feature_id") == [(1,)]


def test_gaps(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    # The hole in the last polygon is on purpose, so it is not a gap.
    hole = "POLYGON((20 0,30 0,30 9,20 9,20 0),(22 2,24 2,24 4,22 4,22 2))"
    layer = make_vector(*RING, hole)
    result = tools.check_gaps(layer, context=context)
    assert read_rows(workspace, result, "feature_id, feature_ids, area") == [
        (1, "1, 2, 3, 4", near(4))
    ]
    result = tools.check_gaps(layer, maximum_area=3, context=context)
    assert read_rows(workspace, result, "area") == []
    # An island in the gap is not a part of it.
    island = make_vector(box(0, 0, 9, 3), box(0, 6, 9, 3), box(0, 3, 3, 3),
                         box(6, 3, 3, 3), box(4, 4, 1, 1))  # fmt: skip
    result = tools.check_gaps(island, context=context)
    assert read_rows(workspace, result, "area, ST_Area(geom)") == [(near(8), near(8))]


def test_duplicate_geometries(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 5 0)", "LINESTRING(0 0, 6 0)", "LINESTRING(5 0, 0 0)"
    )
    result = tools.check_duplicate_geometries(layer, context=context)
    columns = "fid, feature_id, duplicate_of, problem, name"
    assert read_rows(workspace, result, columns) == [
        (3, 3, 1, "Same shape as feature 1", "f3")
    ]


def test_duplicate_vertices(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 5 0, 5 0, 9 0)", "MULTILINESTRING((0 0, 1 0), (1 0, 2 0))"
    )
    result = tools.check_duplicate_vertices(layer, context=context)
    assert read_rows(workspace, result, f"feature_id, {CENTRE}") == [
        (1, near(5), near(0))
    ]


def test_empty_geometries(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(1 1)")
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL("UPDATE {} SET geom = NULL WHERE fid = 2").format(
                workspace.relation(layer)
            )
        )
    result = tools.check_empty_geometries(layer, context=context)
    assert read_rows(workspace, result, "feature_id, problem, name") == [
        (2, "No geometry", "f2")
    ]


def test_features_not_inside(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    boundary = make_vector(box(0, 0, 5, 10), box(5, 0, 5, 10))
    layer = make_vector(box(2, 2, 6, 2), box(8, 0, 5, 2), box(50, 50, 1, 1))
    result = tools.check_features_not_inside(layer, boundary, context=context)
    rows = read_rows(workspace, result, "feature_id, problem, ST_Area(geom)")
    assert sorted(rows) == [
        (2, "Partly outside", near(6)),
        (3, "Completely outside", near(1)),
    ]


def test_points_outside(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(5 5)", "MULTIPOINT((10 5), (11 5))", "POINT(50 0)")
    result = tools.check_points_outside_polygons(
        layer, make_vector(SQUARE), context=context
    )
    rows = read_rows(workspace, result, f"feature_id, {CENTRE}")
    assert sorted(rows) == [(2, near(11), near(5)), (3, near(50), near(0))]
    lines = make_vector("LINESTRING(0 5, 10 5)")
    result = tools.check_points_outside_lines(
        layer, lines, tolerance=1, context=context
    )
    assert read_rows(workspace, result, "feature_id") == [(3,)]


# A street from (0, 0) to (10, 0), one that touches its middle, one that stops
# 1 short of it, and a closed one.
STREETS = (
    "LINESTRING(0 0, 10 0)",
    "LINESTRING(5 0, 5 9)",
    "LINESTRING(8 1, 8 9)",
    "LINESTRING(20 0, 25 0, 25 5, 20 5, 20 0)",
)


def test_dangling_ends(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.check_dangling_line_ends(make_vector(*STREETS), context=context)
    rows = read_rows(workspace, result, f"feature_id, {CENTRE}")
    assert sorted(rows) == [
        (1, near(0), near(0)),
        (1, near(10), near(0)),
        (2, near(5), near(9)),
        (3, near(8), near(1)),
        (3, near(8), near(9)),
    ]
    with pytest.raises(ToolError, match="expected lines"):
        tools.check_dangling_line_ends(make_vector(SQUARE), context=context)


def test_undershoots(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.check_undershoots(
        make_vector(*STREETS), distance=1.5, context=context
    )
    columns = f"feature_id, near_id, gap, problem, {CENTRE}"
    assert read_rows(workspace, result, columns) == [
        (
            3,
            1,
            near(1),
            "Start of the line nearly touches feature 1",
            near(8),
            near(1),
        )
    ]


def test_pseudo_nodes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 5 0)",
        "LINESTRING(9 0, 5 0)",
        "LINESTRING(9 0, 9 5)",
        "LINESTRING(9 0, 9 -5)",
    )
    result = tools.check_pseudo_nodes(layer, context=context)
    assert read_rows(workspace, result, f"feature_id, other_id, {CENTRE}") == [
        (1, 2, near(5), near(0))
    ]


def test_crossings_without_node(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 5 0, 10 0)",
        "LINESTRING(5 -5, 5 0, 5 5)",
        "LINESTRING(7 -5, 7 5)",
    )
    result = tools.check_line_crossings_without_node(layer, context=context)
    assert read_rows(workspace, result, f"feature_id, other_id, {CENTRE}") == [
        (1, 3, near(7), near(0))
    ]


def test_small_segments(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(0 0, 9 0, 9 1, 0 1)")
    result = tools.check_small_segments(layer, minimum_length=2, context=context)
    assert read_rows(workspace, result, "feature_id, length") == [(1, near(1))]


def test_small_and_thin_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, box(20, 0, 60, 1), box(0, 20, 2, 2))
    result = tools.check_small_polygons(layer, minimum_area=5, context=context)
    assert read_rows(workspace, result, "feature_id, area") == [(3, near(4))]
    result = tools.check_sliver_polygons(layer, context=context)
    assert read_rows(workspace, result, "feature_id, area, compactness") == [
        (2, near(60), near(4 * 3.14159265359 * 60 / 122**2))
    ]
    result = tools.check_sliver_polygons(layer, maximum_area=50, context=context)
    assert read_rows(workspace, result, "feature_id") == []


def test_holes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,4 2,4 4,2 4,2 2),(6 6,7 6,7 7,6 7,6 6))"
    )
    result = tools.check_holes(layer, context=context)
    assert sorted(read_rows(workspace, result, "area")) == [(near(1),), (near(4),)]
    result = tools.check_holes(layer, maximum_area=2, context=context)
    assert read_rows(workspace, result, "area, ST_Area(geom)") == [(near(1), near(1))]


def test_coverage(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    # The second polygon overlaps the first; the others match.
    layer = make_vector(box(0, 0, 10, 10), box(9, 0, 10, 10), box(19, 0, 5, 10))
    result = tools.check_polygon_coverage(layer, context=context)
    rows = read_rows(workspace, result, "feature_id")
    assert sorted(rows) == [(1,), (2,)]
    assert result.geom_type == "MultiLineString"


def test_coverage_of_polygons_with_heights(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "POLYGON Z ((0 0 1, 0 10 1, 10 10 1, 10 0 1, 0 0 1))",
        "POLYGON Z ((10 0 2, 10 4 2, 20 4 2, 20 0 2, 10 0 2))",
    )
    result = tools.check_polygon_coverage(layer, context=context)
    # The corner in the middle of the border is only in one of them.
    assert read_rows(workspace, result, "feature_id") == [(1,), (2,)]


def test_narrow_gaps_in_a_coverage(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A gap of 1 m, 10 m long, between two squares."""
    layer = make_vector(SQUARE, box(11, 0, 10, 10))
    for width, count in ((0, 0), (0.5, 0), (2, 2)):
        result = tools.check_polygon_coverage(layer, gap_width=width, context=context)
        rows = read_rows(workspace, result, "ST_Length(geom)")
        assert rows == [(near(10),)] * count
