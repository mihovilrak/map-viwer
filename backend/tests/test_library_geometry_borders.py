"""Integration: the borders that polygons share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library._vertices import read_parts, write_part
from mapviewer.library.geometry_borders import add_vertices, border_lines
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]


def box(x: float, y: float, width: float, height: float) -> str:
    right, top = x + width, y + height
    return f"POLYGON(({x} {y},{right} {y},{right} {top},{x} {top},{x} {y}))"


# One large square, with two small ones on its right side.
SHAPES = [box(0, 0, 10, 10), box(10, 0, 5, 4), box(10, 4, 5, 6)]


# --- missing vertices


@pytest.mark.integration
def test_missing_border_vertices(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*SHAPES, box(100, 0, 5, 5))
    result = tools.check_missing_border_vertices(layer, context=context)
    columns = "feature_id, near_id, problem, ST_AsText(geom)"
    assert read_rows(workspace, result, columns) == [
        (1, 2, "No vertex at a corner of feature 2", "MULTIPOINT((10 4))")
    ]
    repaired = tools.add_missing_border_vertices(layer, context=context)
    rows = read_rows(workspace, repaired, "name, ST_AsText(geom)")
    assert rows[0] == ("f1", "MULTIPOLYGON(((0 0,10 0,10 4,10 10,0 10,0 0)))")
    assert rows[1:] == read_rows(workspace, layer, "name, ST_AsText(geom)")[1:]
    again = tools.check_missing_border_vertices(repaired, context=context)
    assert read_rows(workspace, again, "fid") == []
    # Now the other tools for coverages accept the layer.
    with pytest.raises(ToolError, match="do not match"):
        tools.dissolve_coverage(layer, context=context)
    whole = tools.dissolve_coverage(repaired, context=context)
    assert read_rows(workspace, whole, "ST_Area(geom)") == approx([(175,)])


@pytest.mark.integration
def test_missing_vertices_within_a_tolerance(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A corner 5 cm beside the border counts if the tolerance is larger."""
    layer = make_vector(box(0, 0, 10, 10), box(10.05, 4, 5, 3))
    for tolerance, count in ((0.04, 0), (0.06, 2)):
        found = tools.check_missing_border_vertices(
            layer, tolerance=tolerance, context=context
        )
        assert len(read_rows(workspace, found, "fid")) == count
    repaired = tools.add_missing_border_vertices(layer, tolerance=0.06, context=context)
    text = "ST_AsText(geom)"
    assert read_rows(workspace, repaired, text)[0] == (
        "MULTIPOLYGON(((0 0,10 0,10.05 4,10.05 7,10 10,0 10,0 0)))",
    )


@pytest.mark.integration
def test_missing_vertices_of_holes_and_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The vertices go to the ring where they belong; heights are interpolated."""
    layer = make_vector(
        "MULTIPOLYGON Z (((50 0 1,60 0 1,60 9 1,50 0 1)),"
        "((0 0 0,30 0 0,30 30 0,0 30 0,0 0 0),"
        "(10 10 0,10 20 10,20 20 10,20 10 0,10 10 0)))",
        "POLYGON Z ((10 10 5,20 10 5,20 15 5,10 15 5,10 10 5))",
    )
    result = tools.add_missing_border_vertices(layer, context=context)
    [(text,), _] = read_rows(workspace, result, "ST_AsText(geom)")
    assert text == (
        "MULTIPOLYGON Z (((50 0 1,60 0 1,60 9 1,50 0 1)),"
        "((0 0 0,30 0 0,30 30 0,0 30 0,0 0 0),"
        "(10 10 0,10 15 5,10 20 10,20 20 10,20 15 5,20 10 0,10 10 0)))"
    )


@pytest.mark.integration
def test_missing_vertices_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The new vertex has exactly the coordinates of the neighbour's."""
    layer = make_vector(box(16, 45, 0.01, 0.01), box(16.01, 45, 0.01, 0.003), srid=4326)
    result = tools.add_missing_border_vertices(layer, tolerance=0.01, context=context)
    corner = "(SELECT count(*) FROM ST_DumpPoints(geom) AS p"
    corner += " WHERE ST_X(p.geom) = 16.01 AND ST_Y(p.geom) = 45.003)"
    assert read_rows(workspace, result, corner) == [(1,), (1,)]


def test_vertices_on_one_side_are_sorted() -> None:
    ring = np.array([[0, 0], [10, 0], [10, 10], [0, 0.0]])
    shape = write_part("polygon", [ring])
    new = add_vertices(shape, np.array([[7, 0], [2, 0], [10, 5], [4, 0.0]]))
    assert new is not None
    [(_, [path])] = read_parts(new)
    assert path.tolist() == [
        *([0, 0], [2, 0], [4, 0], [7, 0], [10, 0], [10, 5], [10, 10], [0, 0])
    ]


# --- edges


def edges(
    workspace: Workspace, context: RunContext, layer: Vector, **settings: Any
) -> list[tuple[Any, ...]]:
    result = tools.coverage_edges(layer, context=context, **settings)
    columns = "left_id, right_id, ST_AsText(ST_GeometryN(geom, 1)), border_length"
    return read_rows(workspace, result, columns)


@pytest.mark.integration
def test_coverage_edges(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Two squares side by side: one shared border, and one line around each."""
    layer = make_vector(box(0, 0, 10, 10), box(10, 0, 10, 10))
    wanted = [
        (1, None, "LINESTRING(10 10,0 10,0 0,10 0)", 30),
        (1, 2, "LINESTRING(10 0,10 10)", 10),
        (2, None, "LINESTRING(10 0,20 0,20 10,10 10)", 30),
    ]
    found = edges(workspace, context, layer)
    assert sorted(found, key=str) == approx(sorted(wanted, key=str))
    assert edges(workspace, context, layer, edges="shared") == approx([wanted[1]])
    outer = edges(workspace, context, layer, edges="outer")
    assert sorted(outer, key=str) == approx([wanted[0], wanted[2]])


@pytest.mark.integration
def test_edges_of_islands(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A polygon that fills the hole of another one: its border is a closed line."""
    layer = make_vector(
        "POLYGON((0 0,30 0,30 30,0 30,0 0),(10 10,10 20,20 20,20 10,10 10))",
        box(10, 10, 10, 10),
        box(100, 0, 5, 5),
    )
    rows = edges(workspace, context, layer)
    assert sorted((row[0], row[1] or 0, row[3]) for row in rows) == approx(
        [(1, 0, 120), (1, 2, 40), (3, 0, 20)]
    )
    [text] = [row[2] for row in rows if row[1] == 2]
    assert text == "LINESTRING(10 10,10 20,20 20,20 10,10 10)"


@pytest.mark.integration
def test_edges_of_a_grid(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Every border is there once, and has its polygons on the right sides."""
    layer = make_vector(
        *(box(x, y, 10, 10) for y in range(0, 40, 10) for x in range(0, 30, 10))
    )
    result = tools.coverage_edges(layer, context=context)
    # 4 corners have two borders only: 31 sides of cells, less the 4 that go on.
    assert len(read_rows(workspace, result, "fid")) == 31 - 4
    query = sql.SQL(
        "SELECT sum(ST_Length(e.geom)), bool_and(ST_Contains(l.geom, s.left)),"
        " bool_and(r.geom IS NULL OR ST_Contains(r.geom, s.right)) FROM {} AS e"
        " CROSS JOIN LATERAL (SELECT"
        " ST_LineInterpolatePoint(ST_OffsetCurve(ST_GeometryN(e.geom, 1), 1), 0.4)"
        " AS left, ST_LineInterpolatePoint("
        "ST_OffsetCurve(ST_GeometryN(e.geom, 1), -1), 0.4) AS right) AS s"
        " JOIN {} AS l ON l.fid = e.left_id LEFT JOIN {} AS r ON r.fid = e.right_id"
    ).format(
        workspace.relation(result), workspace.relation(layer), workspace.relation(layer)
    )
    with workspace.connection() as conn:
        assert conn.execute(query).fetchone() == (310, True, True)


@pytest.mark.integration
def test_edges_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(box(16, 45, 0.01, 0.01), box(16.01, 45, 0.01, 0.01), srid=4326)
    [(left, right, text, length)] = edges(workspace, context, layer, edges="shared")
    assert (left, right) == (1, 2)
    assert text == "LINESTRING(16.01 45,16.01 45.01)"
    assert length == pytest.approx(1111.3, abs=0.5)


def test_lines_end_where_three_borders_meet() -> None:
    def ring(*places: tuple[int, int]) -> np.ndarray:
        return np.array([*places, places[0]], float)

    west = ring((0, 0), (1, 0), (1, 1), (1, 2), (0, 2))
    lines = border_lines(
        [
            west,
            ring((1, 0), (2, 0), (2, 1), (1, 1)),
            ring((1, 1), (2, 1), (2, 2), (1, 2)),
        ],
        [1, 2, 3],
    )
    found = {(left, right): path.tolist() for path, left, right in lines}
    assert len(found) == len(lines) == 6
    assert found[1, 2] == [[1, 0], [1, 1]]
    assert found[1, 3] == [[1, 1], [1, 2]]
    assert found[2, 3] == [[2, 1], [1, 1]]
    assert border_lines([], []) == []
    with pytest.raises(ToolError, match="overlap"):
        border_lines([west, west], [1, 2])


@pytest.mark.integration
def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    line, bad = make_vector("LINESTRING(0 0,1 1)"), make_vector(*SHAPES)
    for tool in (
        *("check_missing_border_vertices", "add_missing_border_vertices"),
        "coverage_edges",
    ):
        with pytest.raises(ToolError, match="expected polygons"):
            tools[tool](line, context=context)
    with pytest.raises(ToolError, match="do not match the borders"):
        tools.coverage_edges(bad, context=context)
