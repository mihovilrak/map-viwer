"""Integration: tools for positions along lines, measures and tracks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]


BENT = "LINESTRING(0 0, 100 0, 100 50)"
TWO_PARTS = "MULTILINESTRING((0 10, 30 10), (40 10, 60 10))"
LONG = "MULTILINESTRING((0 0, 250 0), (300 0, 1050.5 0))"
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "create_stationing",
            [BENT],
            {},
            f"name, station, label, angle, {XY}",
            [
                ("f1", 0, "0+000", 90, 0, 0),
                ("f1", 100, "0+100", 45, 100, 0),
                ("f1", 150, "0+150", 0, 100, 50),
            ],
        ),
        (
            "create_stationing",
            [LONG],
            {"spacing": 250, "start_value": 500},
            f"station, label, {XY}",
            [
                (500, "0+500", 0, 0),
                (750, "0+750", 300, 0),
                (1000, "1+000", 550, 0),
                (1250, "1+250", 800, 0),
                (1500, "1+500", 1050, 0),
                (1500.5, "1+500.5", 1050.5, 0),
            ],
        ),
        (
            "create_stationing",
            [BENT],
            {"spacing": 100, "end": False},
            "station",
            [(0,), (100,)],
        ),
        (
            "add_measures",
            [BENT, TWO_PARTS],
            {"start": 10},
            "fid, ST_MMin(geom), ST_MMax(geom),"
            " ST_M(ST_EndPoint(ST_GeometryN(geom, 1)))",
            [(1, 10, 160, 160), (2, 10, 60, 40)],
        ),
        (
            "add_measures",
            [BENT],
            {"start": 5, "end": 8},
            "ST_MMin(geom), ST_MMax(geom)",
            [(5, 8)],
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


def test_locate_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.locate_points_along_lines(
        make_vector(
            "POINT(50 0.5)", "POINT(100 25)", "POINT(20 500)", "MULTIPOINT((45 11))"
        ),
        make_vector(BENT, TWO_PARTS),
        line_field="name",
        maximum_distance=100,
        context=context,
    )
    columns = f'fid, name, line_name, line_id, along, "offset", {XY}'
    assert read_rows(workspace, result, columns) == approx(
        [
            (1, "f1", "f1", 1, 50, 0.5, 50, 0.5),
            (2, "f2", "f1", 1, 125, 0, 100, 25),
            (3, "f3", None, None, None, None, 20, 500),
            (4, "f4", "f2", 2, 35, 1, 45, 11),
        ]
    )


def test_locate_points_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.locate_points_along_lines(
        make_vector("POINT(16.005 45)", srid=4326),
        make_vector("LINESTRING(16 45, 16.01 45)", srid=4326),
        context=context,
    )
    [(along,)] = read_rows(workspace, result, "along")
    assert along == pytest.approx(394.2, rel=2e-3)  # half of 0.01 degrees


@pytest.fixture
def events(workspace: Workspace) -> Table:
    """Events on the lines f1 and f2; the last three are not on a line."""
    return workspace.create_table(
        sql.SQL(
            "SELECT * FROM (VALUES (1, 'f1', 10, 120, 5.0), (2, 'f2', 35, 45, 0),"
            " (3, 'f2', 50, 10, NULL), (4, 'f9', 5, 6, 0), (5, 'f1', 500, 600, 0),"
            " (6, 'f1', NULL, NULL, 0)) AS v(fid, line, a, b, aside)"
        )
    )


def test_events_to_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, events: Table
) -> None:
    result = tools.events_from_table_to_points(
        make_vector(BENT, TWO_PARTS),
        events,
        line_field="name",
        event_line_field="line",
        distance_field="a",
        offset_field="aside",
        context=context,
    )
    assert read_rows(workspace, result, f"fid, line, {XY}") == approx(
        [(1, "f1", 10, 5), (2, "f2", 45, 10), (3, "f2", 60, 10)]
    )
    assert context.entries[-1].message.startswith("3 events were left out")


def test_events_to_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, events: Table
) -> None:
    result = tools.events_from_table_to_lines(
        make_vector(BENT, TWO_PARTS),
        events,
        line_field="name",
        event_line_field="line",
        from_field="a",
        to_field="b",
        context=context,
    )
    assert read_rows(workspace, result, f"fid, {BOX}, ST_Length(geom)") == approx(
        [(1, 10, 0, 100, 20, 110), (2, 45, 10, 55, 10, 10), (3, 10, 10, 60, 10, 40)]
    )


def test_events_to_lines_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Distances are metres; 0.001 degrees on the 45th parallel are 78.85 m."""
    events = workspace.create_table(
        sql.SQL(
            "SELECT * FROM (VALUES (1, 'f1', 78.85, 236.55), (2, 'f1', 394.2, 0),"
            " (3, 'f1', 5, 5), (4, 'f1', 700, 900), (5, 'f1', -50, 78.85))"
            " AS v(fid, line, a, b)"
        )
    )
    result = tools.events_from_table_to_lines(
        make_vector("LINESTRING(16.01 45, 16 45)", srid=4326),
        events,
        **{"line_field": "name", "event_line_field": "line"},
        **{"from_field": "a", "to_field": "b"},
        context=context,
    )
    # The line runs to the west. Event 3 has no length; 4 ends with the line, and 5
    # starts with it.
    found = read_rows(workspace, result, "fid, ST_XMax(geom), ST_XMin(geom)")
    assert [row[0] for row in found] == [1, 2, 4, 5]
    assert [v for row in found for v in row[1:]] == pytest.approx(
        [16.009, 16.007, 16.01, 16.005, 16.01 - 0.700 / 78.85, 16, 16.01, 16.009],
        abs=1e-5,
    )


def test_lines_need_their_own_name(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, events: Table
) -> None:
    lines = make_vector(BENT, TWO_PARTS)
    same = workspace.create_like(
        lines,
        sql.SQL("SELECT a.fid, a.geom, 'f1' AS name FROM {} AS a").format(
            workspace.relation(lines)
        ),
    )
    with pytest.raises(ToolError, match='have the value "f1"'):
        tools.events_from_table_to_points(
            same,
            events,
            line_field="name",
            event_line_field="line",
            distance_field="a",
            context=context,
        )


def test_measures(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(BENT, "LINESTRING(0 9, 5 9)")
    with pytest.raises(ToolError, match="no measures"):
        tools.locate_by_measure(layer, measure=5, context=context)
    measured = tools.add_measures(layer, context=context)
    places = tools.locate_by_measure(measured, measure=120, context=context)
    assert read_rows(workspace, places, f"fid, {XY}") == approx([(1, 100, 20)])
    parts = tools.segments_by_measure_range(
        measured, lowest=90, highest=110, context=context
    )
    assert read_rows(workspace, parts, f"fid, {BOX}") == approx([(1, 90, 0, 100, 10)])


def test_tracks(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(3 4)", "POINT(0 0)", "POINT(3 10)", "POINT(7 7)")
    fixes = workspace.create_like(
        layer,
        sql.SQL(
            "SELECT a.fid, a.geom, CASE WHEN a.fid < 4 THEN 'x' ELSE 'y' END AS id,"
            " timestamp '1970-01-01' + CASE a.fid WHEN 1 THEN 60 WHEN 2 THEN 30"
            " ELSE 90 END * interval '1 second' AS seen FROM {} AS a"
        ).format(workspace.relation(layer)),
    )
    result = tools.build_tracks_from_points(
        fixes, time_field="seen", object_field="id", context=context
    )
    columns = (
        "id, points, extract(epoch FROM end_time - start_time)::integer, length,"
        " ST_MMin(geom), ST_MMax(geom), ST_Length(geom)"
    )
    assert read_rows(workspace, result, columns) == approx(
        [("x", 3, 60, 11, 30, 90, 11)]
    )


def test_measures_of_lines_without_length(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """They were "not a number", and layers with other shapes were refused."""
    layer = make_vector(
        "LINESTRING(5 5, 5 5)",
        "LINESTRING(0 0, 10 0)",
        "LINESTRING Z (0 0 7, 0 0 7)",
        "POINT(1 1)",
    )
    result = tools.add_measures(layer, start=2, end=4, context=context)
    assert read_rows(
        workspace,
        result,
        "fid, (SELECT ARRAY[ST_M(ST_StartPoint(l)), ST_M(ST_EndPoint(l))]"
        " FROM ST_GeometryN(geom, 1) AS l)",
    ) == [(1, [2, 2]), (2, [2, 4]), (3, [2, 2])]


def test_locate_points_of_a_mixed_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.locate_points_along_lines(
        make_vector("LINESTRING(0 0, 1 1)", "POINT(30 4)"),
        make_vector("LINESTRING(0 0, 100 0)"),
        context=context,
    )
    assert read_rows(workspace, result, 'fid, along, "offset"') == approx(
        [(1, None, None), (2, 30, 4)]
    )
