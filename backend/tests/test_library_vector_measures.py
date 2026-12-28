"""Integration: tools that write measurements to fields."""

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


WITH_HOLE = "POLYGON((0 0,0 100,100 100,100 0,0 0),(10 10,30 10,30 30,10 30,10 10))"
SQUARE = "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0))"
STRIP = "POLYGON((0 0, 0 20, 100 20, 100 0, 0 0))"
BENT = "LINESTRING(0 0, 100 0, 100 50)"
HILL = "LINESTRING Z (0 0 0, 3 0 4, 6 0 1)"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "add_geometry_attributes",
            [WITH_HOLE],
            {},
            "fid, name, area, perimeter",
            [(1, "f1", 9600, 480)],
        ),
        ("add_geometry_attributes", [BENT], {}, "length", [(150,)]),
        ("add_geometry_attributes", ["POINT(3 4)"], {}, "x, y", [(3, 4)]),
        (
            "add_geometry_attributes",
            [SQUARE, BENT, "POINT(3 4)"],
            {},
            "area, perimeter, length, x, y",
            [
                (10_000, 400, None, None, None),
                (None, None, 150, None, None),
                (None, None, None, 3, 4),
            ],
        ),
        ("add_x_and_y_fields", [SQUARE], {"crs": "EPSG:3765"}, "x, y", [(50, 50)]),
        ("3d_length", [HILL], {}, "fid, length_3d", [(1, 5 + 18**0.5)]),
        (
            "climb_along_line",
            [HILL, "LINESTRING Z (0 0 5, 1 0 5)"],
            {},
            "fid, ascent, descent",
            [(1, 4, 3), (2, 0, 0)],
        ),
        ("compactness", [SQUARE], {}, "compactness", [(0.7853981634,)]),
        ("elongation", [SQUARE, STRIP], {}, "elongation", [(1,), (5,)]),
        (
            "main_orientation",
            [STRIP, "LINESTRING(0 0, 5 -5)", "LINESTRING(0 0, -5 -5)"],
            {},
            "orientation",
            [(90,), (135,), (45,)],
        ),
        (
            "line_azimuth",
            [
                "LINESTRING(0 0, 5 9, 0 -5)",
                "LINESTRING(0 0, 5 5)",
                "LINESTRING(0 0, 5 5, 0 5, 0 0)",
            ],
            {},
            "azimuth",
            [(180,), (45,), (None,)],
        ),
        (
            "line_sinuosity",
            ["LINESTRING(0 0, 3 0, 3 4)", "MULTILINESTRING((0 0, 1 0), (5 0, 6 0))"],
            {},
            "sinuosity",
            [(1.4,), (None,)],
        ),
        ("vertex_count", [WITH_HOLE, BENT], {}, "vertices", [(10,), (3,)]),
        (
            "feature_extent_fields",
            [BENT],
            {},
            "x_minimum, y_minimum, x_maximum, y_maximum",
            [(0, 0, 100, 50)],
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


def test_roundness(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.roundness(make_vector(SQUARE), context=context)
    [(value,)] = read_rows(workspace, result, "roundness")
    assert value == pytest.approx(0.6366, abs=1e-3)


def test_true_measurements(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    square = make_vector("POLYGON((16 45, 17 45, 17 46, 16 46, 16 45))", srid=4326)
    result = tools.ellipsoidal_length(
        tools.ellipsoidal_area(square, context=context), context=context
    )
    [(area, length)] = read_rows(
        workspace, result, "ellipsoidal_area, ellipsoidal_length"
    )
    # one degree is 111.1 km to the north and 78.8 or 77.5 km to the east
    assert area == pytest.approx(8.686e9, rel=2e-3)
    assert length == pytest.approx(378_600, rel=2e-3)
    line = make_vector("LINESTRING(16 45, 17 45)", srid=4326)
    result = tools.ellipsoidal_length(line, context=context)
    [(length,)] = read_rows(workspace, result, "ellipsoidal_length")
    assert length == pytest.approx(78_847, rel=1e-3)


def test_azimuth_from_true_north(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(16 45, 16 45.01)", srid=4326)
    result = tools.line_azimuth(layer, context=context)
    assert read_rows(workspace, result, "azimuth") == approx([(0,)])


def test_codes_and_text(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(-126 48)", srid=4326)
    result = tools.wkt_field(
        tools.geohash_field(layer, length=5, context=context), context=context
    )
    back = "ST_X(ST_GeometryN(ST_GeomFromText(wkt), 1))"
    assert read_rows(workspace, result, f"geohash, {back}") == [("c0w3h", -126.0)]


def test_coordinates_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1781111.8524 5621521.4862)", srid=3857)
    result = tools.add_x_and_y_fields(layer, context=context)
    [row] = read_rows(workspace, result, "x, y")
    assert row == pytest.approx((16, 45), abs=1e-6)


def test_existing_fields_stay(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    once = tools.vertex_count(make_vector(BENT), context=context)
    twice = tools.vertex_count(once, context=context)
    assert read_rows(workspace, twice, "vertices, vertices_2") == [(3, 3)]


def test_wrong_input(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(BENT)
    with pytest.raises(ToolError, match="no heights"):
        tools["3d_length"](layer, context=context)
    with pytest.raises(ToolError, match="coordinate system is not known"):
        tools.add_x_and_y_fields(layer, crs=999_999, context=context)
    with pytest.raises(ToolError, match="not a polygon layer"):
        tools.compactness(layer, context=context)
