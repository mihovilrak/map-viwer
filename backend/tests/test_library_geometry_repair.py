"""Integration: tools that repair geometries and coverages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.geometry_repair import colour
from mapviewer.postgis import Workspace

from conftest import read_rows

library.load()

MakeVector = Callable[..., Vector]


def box(x: int, y: int, width: int, height: int) -> str:
    """Rectangle as WKT."""
    right, top = x + width, y + height
    return f"POLYGON(({x} {y}, {right} {y}, {right} {top}, {x} {top}, {x} {y}))"


SQUARE = box(0, 0, 10, 10)
BOW_TIE = "POLYGON((0 0, 10 10, 10 0, 0 10, 0 0))"


def near(value: float) -> Any:
    return pytest.approx(value, abs=1e-6)


def test_colours_of_neighbours_differ() -> None:
    # Four nodes that all touch each other, one that touches only the first.
    pairs = [(a, b) for a in range(1, 5) for b in range(1, 5) if a != b]
    result = colour([1, 2, 3, 4, 5, 6], [*pairs, (1, 5), (5, 1)])
    assert all(result[a] != result[b] for a, b in [*pairs, (1, 5)])
    assert sorted(set(result.values())) == [1, 2, 3, 4]
    assert result[6] == 1


@pytest.mark.integration
@pytest.mark.parametrize("method", ["linework", "structure"])
def test_fix_geometries(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, method: str
) -> None:
    layer = make_vector(SQUARE, BOW_TIE)
    result = tools.fix_geometries(layer, method=method, context=context)
    columns = "fid, name, value, ST_IsValid(geom)"
    assert read_rows(workspace, result, columns) == [
        (1, "f1", 1.0, True),
        (2, "f2", 2.0, True),
    ]
    assert result.geom_type == "MultiPolygon"
    assert read_rows(workspace, result, "ST_Area(geom)") == [(near(100),), (near(50),)]
    assert "1 invalid geometries" in [entry.message for entry in context.entries]


@pytest.mark.integration
def test_make_lines_simple(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 10 0, 10 5, 5 5, 5 -5)", "LINESTRING(0 0, 1 0)"
    )
    result = tools.make_lines_simple(layer, context=context)
    columns = "fid, ST_IsSimple(geom), ST_NumGeometries(geom), ST_Length(geom)"
    assert read_rows(workspace, result, columns) == [
        (1, True, 4, near(30)),
        (2, True, 1, near(1)),
    ]
    problems = tools.check_self_intersections(result, context=context)
    assert read_rows(workspace, problems, "feature_id") == []


@pytest.mark.integration
def test_right_hand_rule(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, "POLYGON((0 0, 0 9, 9 9, 9 0, 0 0))")
    result = tools.force_right_hand_rule(layer, context=context)
    assert read_rows(workspace, result, "ST_IsPolygonCW(geom)") == [(True,), (True,)]


@pytest.mark.integration
def test_delete_duplicates(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(1 1)", "POINT(1 1)")
    result = tools.delete_duplicate_geometries(layer, context=context)
    assert read_rows(workspace, result, "fid, name") == [(1, "f1"), (2, "f2")]
    assert "2 duplicates removed" in [entry.message for entry in context.entries]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("keep", "expected"),
    [
        ("lowest id", [100, 60, 0]),
        ("largest", [100, 60, 0]),
        ("smallest", [90, 20, 50]),
    ],
)
def test_delete_overlaps(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    keep: str,
    expected: list[int],
) -> None:
    # The first two are equally large and share 40; the third lies within the second
    # and shares 10 with the first. Together they always cover 160.
    layer = make_vector(box(0, 0, 10, 10), box(6, 0, 10, 10), box(9, 0, 5, 10))
    result = tools.delete_overlaps(layer, keep=keep, context=context)
    assert read_rows(workspace, result, "fid, ST_Area(geom)") == [
        (fid, near(area)) for fid, area in enumerate(expected, 1) if area
    ]


@pytest.mark.integration
def test_fill_gaps(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    # The gap from (4, 4) to (7, 6) has its longest borders with the first two.
    layer = make_vector(
        box(0, 0, 10, 4), box(0, 6, 10, 4), box(0, 4, 4, 2), box(7, 4, 3, 2)
    )
    result = tools.fill_gaps(layer, context=context)
    assert read_rows(workspace, result, "fid, ST_Area(geom)") == [
        (1, near(46)),
        (2, near(40)),
        (3, near(8)),
        (4, near(6)),
    ]
    result = tools.fill_gaps(layer, maximum_area=5, context=context)
    assert read_rows(workspace, result, "ST_Area(geom)")[0] == (near(40),)


@pytest.mark.integration
def test_snap_line_ends(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 9 0)",
        "LINESTRING(10 0, 20 0)",
        "LINESTRING(10 0, 10 9)",
        "LINESTRING(50 0, 51 0)",  # would shrink to a point
        "MULTILINESTRING((0 90, 5 90), (6 90, 9 90))",
    )
    result = tools.snap_line_ends_together(layer, distance=1, context=context)
    columns = "fid, name, ST_Length(geom), ST_NumGeometries(geom)"
    assert read_rows(workspace, result, columns) == [
        (1, "f1", near(10), 1),
        (2, "f2", near(10), 1),
        (3, "f3", near(9), 1),
        (4, "f4", near(1), 1),
        (5, "f5", near(9), 2),
    ]


@pytest.mark.integration
def test_dissolve_pseudo_nodes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0, 5 0)", "LINESTRING(5 0, 9 0)", "LINESTRING(90 0, 91 0)"
    )
    result = tools.dissolve_pseudo_nodes(layer, context=context)
    assert sorted(read_rows(workspace, result, "ST_Length(geom)")) == [
        (near(1),),
        (near(9),),
    ]
    result = tools.dissolve_pseudo_nodes(layer, fields="name", context=context)
    rows = read_rows(workspace, result, "name, ST_Length(geom)")
    assert sorted(rows) == [("f1", near(5)), ("f2", near(4)), ("f3", near(1))]


def _needs_geos(workspace: Workspace) -> None:
    with workspace.connection() as conn:
        row = conn.execute("SELECT postgis_geos_version()").fetchone()
    assert row
    if [int(n) for n in row[0].split("-")[0].split(".")[:2]] < [3, 14]:
        pytest.skip(f"needs GEOS 3.14, found {row[0]}")


@pytest.mark.integration
def test_clean_coverage(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    _needs_geos(workspace)
    # An overlap of 1 and a gap of 1.
    layer = make_vector(box(0, 0, 10, 10), box(9, 0, 10, 10), box(20, 0, 10, 10))
    result = tools.clean_coverage(layer, gap_width=2, context=context)
    rows = read_rows(workspace, result, "fid, name, ST_Area(geom)")
    assert [row[:2] for row in rows] == [(1, "f1"), (2, "f2"), (3, "f3")]
    assert sum(row[2] for row in rows) == pytest.approx(300, abs=11)
    after = tools.check_overlaps(result, context=context)
    assert read_rows(workspace, after, "fid") == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overlaps_to", "winners"),
    [
        ("longest border", ("small", "small")),
        ("largest", ("large", "large")),
        ("smallest", ("small", "small")),
        ("first", ("small", "large")),
    ],
)
def test_who_gets_an_overlap(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    overlaps_to: str,
    winners: tuple[str, str],
) -> None:
    """The end of a long strip lies 1 m deep in a small square.

    The overlap of 1 by 2 m touches the rest of the square on 4 m, and the rest of the
    strip on 2 m.
    """
    _needs_geos(workspace)
    square, strip = box(0, 0, 6, 6), box(5, 2, 30, 2)
    found = []
    for shapes in ((square, strip), (strip, square)):
        result = tools.clean_coverage(
            make_vector(*shapes), overlaps_to=overlaps_to, context=context
        )
        areas = [row[0] for row in read_rows(workspace, result, "ST_Area(geom)")]
        assert sum(areas) == pytest.approx(36 + 60 - 2)
        found.append("small" if pytest.approx(36) in areas else "large")
    assert tuple(found) == winners


# Two squares with a detail of 1 in their shared border.
DETAILED = (
    "POLYGON((0 0, 50 0, 50 40, 51 50, 50 60, 50 100, 0 100, 0 0))",
    "POLYGON((50 0, 100 0, 100 100, 50 100, 50 60, 51 50, 50 40, 50 0))",
)


@pytest.mark.integration
def test_simplify_coverage(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*DETAILED)
    result = tools.simplify_coverage(layer, tolerance=10, context=context)
    rows = read_rows(workspace, result, "fid, name, ST_Area(geom), ST_NPoints(geom)")
    assert [row[:2] for row in rows] == [(1, "f1"), (2, "f2")]
    assert sum(row[2] for row in rows) == pytest.approx(10_000)
    assert max(row[3] for row in rows) < 8


@pytest.mark.integration
def test_dissolve_coverage(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*DETAILED)
    result = tools.dissolve_coverage(layer, context=context)
    assert read_rows(workspace, result, "ST_Area(geom)") == [(near(10_000),)]
    result = tools.dissolve_coverage(layer, fields="name", context=context)
    rows = read_rows(workspace, result, "name, ST_Area(geom)")
    assert sorted(rows) == [("f1", near(5010)), ("f2", near(4990))]


@pytest.mark.integration
def test_coverage_tools_refuse_overlaps(
    make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(box(0, 0, 10, 10), box(9, 0, 10, 10))
    with pytest.raises(ToolError, match="Clean coverage"):
        tools.dissolve_coverage(layer, context=context)
    with pytest.raises(ToolError, match="Clean coverage"):
        tools.simplify_coverage(layer, tolerance=1, context=context)


@pytest.mark.integration
def test_colouring(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    # Four squares in a block: neighbours along a border differ, corners may not.
    layer = make_vector(*(box(x, y, 5, 5) for x in (0, 5) for y in (0, 5)))
    result = tools.topological_colouring(layer, context=context)
    assert read_rows(workspace, result, "fid, name, colour") == [
        (1, "f1", 1),
        (2, "f2", 2),
        (3, "f3", 2),
        (4, "f4", 1),
    ]


@pytest.mark.integration
def test_outer_border_of_a_coverage(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Details of 1 m, in the shared border and in the outer one."""
    layer = make_vector(
        "POLYGON((0 0, 25 -1, 50 0, 50 40, 51 50, 50 60, 50 100, 0 100, 0 0))",
        "POLYGON((50 0, 100 0, 100 100, 50 100, 50 60, 51 50, 50 40, 50 0))",
    )
    for outer, corners in ((True, [5, 5]), (False, [6, 5])):
        result = tools.simplify_coverage(
            layer, tolerance=10, outer_border=outer, context=context
        )
        rows = read_rows(workspace, result, "ST_NPoints(geom)")
        assert [row[0] for row in rows] == corners
