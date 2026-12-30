"""Integration: measures from known points, and ranges of heights."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]

TEXT = "ST_AsText(geom, 6)"
VERTICES = (
    "ARRAY(SELECT ARRAY[ST_X(p.geom), ST_Y(p.geom), ST_M(p.geom)]"
    " FROM ST_DumpPoints(geom) AS p ORDER BY p.path)"
)


# --- heights


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ("LINESTRING Z (0 0 0,100 0 100)", ["MULTILINESTRING Z ((20 0 20,60 0 60))"]),
        # up and down again gives two parts
        (
            "LINESTRING Z (0 0 0,100 0 100,200 0 0)",
            ["MULTILINESTRING Z ((20 0 20,60 0 60),(140 0 60,180 0 20))"],
        ),
        # vertices in the range stay; so do flat stretches at its border
        (
            "MULTILINESTRING Z ((0 0 60,5 0 60),(0 9 30,5 9 40,9 9 30),(0 5 0,9 5 9))",
            ["MULTILINESTRING Z ((0 0 60,5 0 60),(0 9 30,5 9 40,9 9 30))"],
        ),
        # measures are interpolated too
        (
            "LINESTRING ZM (0 0 0 7,100 0 100 17)",
            ["MULTILINESTRING ZM ((20 0 20 9,60 0 60 13))"],
        ),
        # only touches the range at one place
        ("LINESTRING Z (0 0 0,100 0 20)", []),
        (
            "GEOMETRYCOLLECTION Z (POINT Z (0 0 30),LINESTRING Z (0 0 30,1 0 30))",
            ["MULTILINESTRING Z ((0 0 30,1 0 30))"],
        ),
    ],
)
def test_segments_by_elevation_range(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    expected: list[str],
) -> None:
    result = tools.segments_by_elevation_range(
        make_vector(shape), lowest=20, highest=60, context=context
    )
    assert [text for (text,) in read_rows(workspace, result, TEXT)] == expected


# --- measures at points


def test_interpolate_measure_at_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    lines = make_vector(
        "LINESTRING M (0 0 100,100 0 300,100 50 310)",
        "MULTILINESTRING M ((0 500 1,10 500 2),(20 500 7,30 500 9))",
        name="roads",
    )
    points = make_vector(
        "POINT(25 -3)",  # a quarter of the first segment
        "POINT(-4 -3)",  # before the start, so the measure of the start
        "MULTIPOINT((102 25),(0 0))",
        "POINT(25 501)",
    )
    columns = 'name, measure, line_id, "offset", ST_AsText(geom)'
    result = tools.interpolate_measure_at_points(points, lines, context=context)
    assert read_rows(workspace, result, columns) == approx(
        [
            ("f1", 150, 1, 3, "MULTIPOINT((25 -3))"),
            ("f2", 100, 1, 5, "MULTIPOINT((-4 -3))"),
            ("f3", 305, 1, 2, "MULTIPOINT((102 25),(0 0))"),
            ("f4", 8, 2, 1, "MULTIPOINT((25 501))"),
        ]
    )
    near = tools.interpolate_measure_at_points(
        points, lines, maximum_distance=2, context=context
    )
    assert read_rows(workspace, near, 'measure, line_id, "offset"') == approx(
        [(None, None, None), (None, None, None), (305, 1, 2), (8, 2, 1)]
    )


# --- calibration


def calibrated(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    lines: list[str],
    points: list[str],
    **settings: Any,
) -> Rows:
    result = tools.calibrate_measures(
        make_vector(*lines),
        make_vector(*points),
        measure_field="value",
        context=context,
        **settings,
    )
    return read_rows(workspace, result, f"name, calibration_points, {VERTICES}")


def test_calibrate_measures(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The points have the measures 1, 2 and 3, and lie 10, 60 and 80 m along."""
    line = ["LINESTRING(0 0,50 0,100 0)"]
    points = ["POINT(10 3)", "POINT(60 -2)", "POINT(80 0)"]
    [row] = calibrated(workspace, make_vector, context, line, points)
    assert row[:2] == ("f1", 3)
    assert np.array(row[2]) == pytest.approx(
        np.array(
            [
                *([0, 0, 0.8], [10, 0, 1], [50, 0, 1.8]),
                *([60, 0, 2], [80, 0, 3], [100, 0, 4]),
            ]
        )
    )
    [row] = calibrated(workspace, make_vector, context, line, points, ends="cut off")
    assert np.array(row[2]) == pytest.approx(
        np.array([[10, 0, 1], [50, 0, 1.8], [60, 0, 2], [80, 0, 3]])
    )


def test_calibrated_measures_can_fall(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    points = ["POINT(100 0)", "POINT(0 0)"]
    [row] = calibrated(
        workspace, make_vector, context, ["LINESTRING M (0 0 9,100 0 9)"], points
    )
    assert np.array(row[2]) == pytest.approx(np.array([[0, 0, 2], [100, 0, 1]]))


def test_calibrate_lines_with_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The gap between the parts does not count; the parts stay parts."""
    lines = make_vector("MULTILINESTRING Z ((0 0 5,40 0 5),(90 0 5,150 0 5))")
    points = make_vector("POINT(20 0)", "POINT(100 0)", "POINT(100 0)")
    result = tools.calibrate_measures(
        lines, points, measure_field="value", context=context
    )
    # 20 m along the measure is 1, 50 m along it is 2.5, the mean of 2 and 3
    assert read_rows(workspace, result, f"calibration_points, {TEXT}") == [
        (
            2,
            "MULTILINESTRING ZM ((0 0 5 0,20 0 5 1,40 0 5 2),"
            "(90 0 5 2,100 0 5 2.5,150 0 5 5))",
        )
    ]


def test_calibrate_nearest_or_named_line(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """At a crossing, the name decides which line a point belongs to."""
    lines = make_vector("LINESTRING(0 0,100 0)", "LINESTRING(50 -50,50 50)")
    points = make_vector("POINT(0 0)", "POINT(50 1)", "POINT(50 -50)", "POINT(50 50)")
    nearest = tools.calibrate_measures(
        lines, points, measure_field="value", context=context
    )
    assert read_rows(workspace, nearest, "name, calibration_points") == [("f2", 3)]
    assert context.entries[-1].message.startswith("1 lines were left out")

    named = tools.field_calculator(
        points,
        field_name="road",
        type="text",
        expression="case when \"value\" < 3 then 'f1' else 'f2' end",
        context=context,
    )
    result = tools.calibrate_measures(
        lines,
        named,
        measure_field="value",
        line_field="name",
        point_line_field="road",
        context=context,
    )
    assert read_rows(
        workspace, result, "name, calibration_points, ST_MMin(geom), ST_MMax(geom)"
    ) == approx([("f1", 2, 1, 3), ("f2", 2, 3, 4)])


def test_calibrate_far_points_are_not_used(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    line, points = ["LINESTRING(0 0,100 0)"], ["POINT(0 9)", "POINT(50 9)"]
    assert len(calibrated(workspace, make_vector, context, line, points)) == 1
    assert (
        calibrated(workspace, make_vector, context, line, points, maximum_distance=8)
        == []
    )


@pytest.mark.parametrize("srid", [4326, 3857])
def test_measures_in_other_systems(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    """The place along the line is measured in metres, whatever the layers have."""
    flat = make_vector("LINESTRING(500000 5000000,500100 5000000,500100 5000300)")
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    points = make_vector("POINT(500000 5000000)", "POINT(500100 5000300)")
    result = tools.calibrate_measures(
        layer, points, measure_field="value", context=context
    )
    corner = "ST_M(ST_PointN(ST_GeometryN(geom, 1), 2))"
    [(m,)] = read_rows(workspace, result, corner)
    assert m == pytest.approx(1.25, abs=1e-4)
    places = tools.interpolate_measure_at_points(
        make_vector("POINT(500104 5000150)"), result, context=context
    )
    [(m, offset)] = read_rows(workspace, places, 'measure, "offset"')
    assert (m, offset) == pytest.approx((1.625, 4), rel=1e-3)


def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    flat, dot = make_vector("LINESTRING(0 0,1 1)"), make_vector("POINT(0 0)")
    high = make_vector("LINESTRING Z (0 0 0,1 1 1)")
    with pytest.raises(ToolError, match="no Z values"):
        tools.segments_by_elevation_range(flat, lowest=0, highest=1, context=context)
    with pytest.raises(ToolError, match="greater than the lowest"):
        tools.segments_by_elevation_range(high, lowest=1, highest=1, context=context)
    with pytest.raises(ToolError, match="not a line layer"):
        tools.segments_by_elevation_range(dot, lowest=0, highest=1, context=context)
    with pytest.raises(ToolError, match="no M values"):
        tools.interpolate_measure_at_points(dot, flat, context=context)
    with pytest.raises(ToolError, match="not a point layer"):
        tools.interpolate_measure_at_points(flat, flat, context=context)
    with pytest.raises(ToolError, match="not a line layer"):
        tools.calibrate_measures(dot, dot, measure_field="value", context=context)
    with pytest.raises(ToolError, match="not a point layer"):
        tools.calibrate_measures(flat, flat, measure_field="value", context=context)
    with pytest.raises(ToolError, match="no field"):
        tools.calibrate_measures(
            flat,
            dot,
            measure_field="nothing",
            context=context,
        )
    with pytest.raises(ToolError, match="of both layers"):
        tools.calibrate_measures(
            flat, dot, measure_field="value", line_field="name", context=context
        )
