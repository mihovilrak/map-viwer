"""Integration: tools that make layers from tables, coordinates and text."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, LiteralString

import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
MakeTable = Callable[[LiteralString], Table]
Rows = list[tuple[Any, ...]]

XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"
END = (
    "ST_X(ST_EndPoint(ST_GeometryN(geom, 1))), ST_Y(ST_EndPoint(ST_GeometryN(geom, 1)))"
)


def approx(rows: Rows) -> list[Any]:
    """Allow small differences in the numbers of rows."""
    return [pytest.approx(row, abs=1e-6, rel=1e-6) for row in rows]


@pytest.fixture
def make_table(workspace: Workspace) -> MakeTable:
    """Create a table from what can follow ``FROM``."""

    def _make(source: LiteralString) -> Table:
        return workspace.create_table(
            sql.SQL("SELECT * FROM {}").format(sql.SQL(source)), name="table"
        )

    return _make


def warnings(context: RunContext) -> list[str]:
    return [e.message for e in context.entries if e.level == "warning"]


def test_points_from_table(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        "(VALUES (1, '15,5', 45.25::numeric, 100, 'a'), (2, 'x', 46, 0, 'b'),"
        " (3, NULL, 46, 0, 'c'), (4, ' 1.6e1 ', -10, NULL, 'd'),"
        " (5, '1', 'NaN', 0, 'e')) AS t(fid, x, y, z, name)"
    )
    result = tools.points_from_table(
        rows, x_field="x", y_field="y", z_field="z", context=context
    )
    assert result.srid == 4326
    assert read_rows(workspace, result, f"fid, name, {XY}, ST_ZMin(geom)") == approx(
        [(1, "a", 15.5, 45.25, 100), (4, "d", 16, -10, 0)]
    )
    assert warnings(context) == [
        "3 rows were left out: a coordinate is missing or not a number"
    ]


def test_points_in_the_wrong_system(make_table: MakeTable, context: RunContext) -> None:
    rows = make_table("(VALUES (1, 459000, 5074000)) AS t(fid, x, y)")
    settings: dict[str, Any] = {"x_field": "x", "y_field": "y", "context": context}
    with pytest.raises(ToolError, match="not degrees"):
        tools.points_from_table(rows, **settings)
    assert tools.points_from_table(rows, crs="epsg:3765", **settings).srid == 3765


def test_fields_without_numbers(make_table: MakeTable, context: RunContext) -> None:
    rows = make_table("(VALUES (1, true, 5)) AS t(fid, x, y)")
    with pytest.raises(ToolError, match="does not hold numbers"):
        tools.points_from_table(rows, x_field="x", y_field="y", context=context)
    with pytest.raises(ToolError, match='no field "z"'):
        tools.points_from_table(rows, x_field="z", y_field="y", context=context)


def test_lines_from_columns(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        "(VALUES (1, 0, 1, 30, 41), (2, 0, 0, 5, NULL)) AS t(fid, a, b, c, d)"
    )
    result = tools.lines_from_start_and_end_columns(
        rows,
        start_x_field="a",
        start_y_field="b",
        end_x_field="c",
        end_y_field="d",
        crs=3765,
        context=context,
    )
    assert read_rows(workspace, result, f"fid, ST_Length(geom), {END}") == approx(
        [(1, 50, 30, 41)]
    )
    assert len(warnings(context)) == 1


def test_bearing_and_distance(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        "(VALUES (1, 16, 45, 90, 1000), (2, 16, 45, 210, 500), (3, 16, 45, NULL, 5))"
        " AS t(fid, x, y, bearing, distance)"
    )
    settings: dict[str, Any] = {
        "x_field": "x",
        "y_field": "y",
        "bearing_field": "bearing",
        "distance_field": "distance",
        "context": context,
    }
    plane = tools.bearing_and_distance_to_line(rows, crs=3765, **settings)
    assert read_rows(workspace, plane, f"fid, {END}") == approx(
        [(1, 1016, 45), (2, 16 - 250, 45 - 433.0127019)]
    )
    globe = tools.bearing_and_distance_to_line(rows, **settings)
    assert read_rows(
        workspace,
        tools.line_azimuth(globe, context=context),
        "ST_Length(geom::geography), azimuth",
    ) == approx([(1000, 90), (500, 210)])


def test_traverse(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        "(VALUES (1, 180, 99, 4), (2, 90, 100, 1), (3, 0, 100, 2), (4, 270, 100, 3))"
        " AS t(fid, bearing, distance, leg)"
    )
    settings: dict[str, Any] = {
        "bearing_field": "bearing",
        "distance_field": "distance",
        "order_field": "leg",
        "x": 10,
        "y": 20,
        "context": context,
    }
    result = tools.traverse_from_bearings(rows, crs=3765, **settings)
    columns = f"legs, length, closing_error, {BOX}, {END}"
    assert read_rows(workspace, result, columns) == approx(
        [(4, 399, 1, 10, 20, 110, 120, 10, 21)]
    )
    with pytest.raises(ToolError, match="in metres"):
        tools.traverse_from_bearings(rows, crs=4326, **settings)
    broken = make_table("(VALUES (1, 5, NULL, 1)) AS t(fid, bearing, distance, leg)")
    with pytest.raises(ToolError, match="1 rows have no"):
        tools.traverse_from_bearings(broken, crs=3765, **settings)


def test_geometry_from_wkt(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        "(VALUES (1, ' POINT(16 45)'), (2, 'SRID=3857;POINT(0 0)'), (3, 'hello'),"
        " (4, NULL), (5, 'polygon((0 0, 1 0, 1 1, 0 0))')) AS t(fid, shape)"
    )
    result = tools.geometry_from_wkt_column(rows, wkt_field="shape", context=context)
    assert result.geom_type == "Geometry"
    assert read_rows(workspace, result, f"fid, {BOX}") == approx(
        [(1, 16, 45, 16, 45), (2, 0, 0, 0, 0), (5, 0, 0, 1, 1)]
    )
    assert warnings(context) == ["2 rows were left out: the text is not a geometry"]
    broken = make_table("(VALUES (1, 'POINT(16 45')) AS t(fid, shape)")
    with pytest.raises(ToolError):
        tools.geometry_from_wkt_column(broken, wkt_field="shape", context=context)


def test_geometry_from_other_formats(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        # POINT(1 2) in WKB
        "(VALUES (1, '0101000000000000000000F03F0000000000000040',"
        """ '{"type": "Point", "coordinates": [1, 2]}', 's0'),"""
        " (2, 'zz', 'none', 'ail')) AS t(fid, wkb, json, hash)"
    )
    wkb = tools.geometry_from_wkb_column(rows, wkb_field="wkb", context=context)
    assert read_rows(workspace, wkb, f"fid, {XY}") == approx([(1, 1, 2)])
    json = tools.geometry_from_geojson_column(
        rows, geojson_field="json", context=context
    )
    assert read_rows(workspace, json, f"fid, {XY}") == approx([(1, 1, 2)])
    # the first cell north and east of 0, 0 is 11.25 by 5.625 degrees
    cell = tools.geometry_from_geohash(rows, geohash_field="hash", context=context)
    assert read_rows(workspace, cell, f"fid, {BOX}") == approx(
        [(1, 0, 0, 11.25, 5.625)]
    )
    assert len(warnings(context)) == 3


def test_binary_geometry(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(16 45)", srid=4326)
    rows = workspace.create_table(
        sql.SQL("SELECT a.fid, ST_AsEWKB(a.geom) AS shape FROM {} AS a").format(
            workspace.relation(layer)
        )
    )
    result = tools.geometry_from_wkb_column(
        rows, wkb_field="shape", crs=3857, context=context
    )
    [row] = read_rows(workspace, result, XY)
    assert row == pytest.approx((1_781_111.85, 5_621_521.49), abs=0.1)


def test_point_and_extent(workspace: Workspace, context: RunContext) -> None:
    point = tools.point_from_coordinates(
        x=459_000, y=5_074_000, crs=3765, name="50% 'x'", context=context
    )
    assert point.srid == 3765
    assert read_rows(workspace, point, f"name, {XY}") == approx(
        [("50% 'x'", 459_000, 5_074_000)]
    )
    with pytest.raises(ToolError, match="not degrees"):
        tools.point_from_coordinates(x=459_000, y=5_074_000, context=context)
    extent = (0, 0, 111_319.4907932736, 111_325.1428663851)  # one degree
    box = tools.polygon_from_extent(extent=extent, context=context)
    assert read_rows(workspace, box, BOX) == approx([(0, 0, 1, 1)])
    with pytest.raises(ToolError, match="no area"):
        tools.polygon_from_extent(extent=(5, 5, 5, 9), context=context)


@pytest.mark.parametrize(
    ("shape", "area"),
    # the oval is a polygon with 64 corners
    [("rectangle", 200), ("oval", 156.828), ("diamond", 100)],
)
def test_shapes_around_points(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    area: float,
) -> None:
    result = tools.rectangles_ovals_and_diamonds(
        make_vector("POINT(100 100)"),
        shape=shape,
        width=20,
        height=10,
        rotation=90,
        context=context,
    )
    [(fid, *box, found)] = read_rows(workspace, result, f"fid, {BOX}, ST_Area(geom)")
    assert fid == 1
    assert box == pytest.approx([95, 90, 105, 110])
    assert found == pytest.approx(area, rel=1e-4)


def test_shapes_with_sizes_from_fields(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.rectangles_ovals_and_diamonds(
        make_vector("POINT(0 0)", "MULTIPOINT((50 0), (90 0))"),
        width_field="value",
        height=1,
        context=context,
    )
    assert read_rows(workspace, result, "name, ST_Area(geom)") == approx(
        [("f1", 1), ("f2", 2), ("f2", 2)]
    )
