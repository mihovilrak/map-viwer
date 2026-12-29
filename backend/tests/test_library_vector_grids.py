"""Integration: tools that make grids."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]


SQUARE = "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0))"
OFF_GRID = "POLYGON((5 7, 5 27, 30 27, 30 7, 5 7))"
CORNERS = ["POINT(0 0)", "POINT(100 50)"]
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "square_grid",
            CORNERS,
            {"size": 50},
            f'"column", "row", {BOX}',
            [(1, 1, 0, 0, 50, 50), (2, 1, 50, 0, 100, 50)],
        ),
        (
            "square_grid",
            [OFF_GRID],
            {"size": 20},
            f'"column", "row", {BOX}',
            [(1, 1, 5, 7, 25, 27), (2, 1, 25, 7, 45, 27)],
        ),
        (
            "square_grid",
            [OFF_GRID],
            {"size": 20, "round_start": True},
            BOX,
            [(0, 0, 20, 20), (20, 0, 40, 20), (0, 20, 20, 40), (20, 20, 40, 40)],
        ),
        (
            "square_grid",
            ["POINT(5 5)", "POINT(95 95)"],
            {"size": 45, "only_at_features": True},
            f'"column", "row", {BOX}',
            [(1, 1, 5, 5, 50, 50), (2, 2, 50, 50, 95, 95)],
        ),
        (
            "rectangular_grid",
            [SQUARE],
            {"width": 100, "height": 40},
            BOX,
            [(0, 0, 100, 40), (0, 40, 100, 80), (0, 80, 100, 120)],
        ),
        (
            "point_grid",
            [SQUARE],
            {"width": 60, "height": 50},
            f'"column", "row", {XY}',
            [(1, 1, 30, 25), (2, 1, 90, 25), (1, 2, 30, 75), (2, 2, 90, 75)],
        ),
        (
            "line_grid",
            CORNERS,
            {"width": 100, "height": 50},
            f"direction, coordinate, {BOX}",
            [
                ("horizontal", 0, 0, 0, 100, 0),
                ("horizontal", 50, 0, 50, 100, 50),
                ("vertical", 0, 0, 0, 0, 50),
                ("vertical", 100, 100, 0, 100, 50),
            ],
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


def test_hexagons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE)
    result = tools.hexagon_grid(layer, side=10, context=context)
    rows = read_rows(workspace, result, "ST_Area(geom), ST_NPoints(geom)")
    assert {count for _, count in rows} == {7}
    assert [area for area, _ in rows] == pytest.approx([259.8076211] * len(rows))
    [(count, covered)] = read_rows(
        workspace,
        tools.dissolve(result, context=context),
        f"count, ST_Covers(ST_Buffer(geom, 0.001), ST_GeomFromText('{SQUARE}', 3765))",
    )
    assert covered
    # 10,000 / 259.8 fit, and some more at the edge
    assert 39 <= count == len(rows) <= 65


def test_cells_are_in_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(16 45, 16.01 45.01)", srid=4326)
    result = tools.square_grid(layer, size=100, context=context)
    assert result.srid == 4326
    areas = read_rows(workspace, result, "ST_Area(geom::geography)")
    # about 788 x 1111 m, slightly turned against the UTM zone
    assert 90 <= len(areas) <= 108
    assert [a for (a,) in areas] == pytest.approx([10_000] * len(areas), rel=2e-3)


def test_grid_of_an_extent(workspace: Workspace, context: RunContext) -> None:
    extent = (1_780_000, 5_620_000, 1_781_000, 5_621_000)
    result = tools.square_grid(extent=extent, size=2000, context=context)
    assert result.srid == 32633
    assert read_rows(workspace, result, "ST_Area(geom)") == approx([(4_000_000,)])
    result = tools.square_grid(extent=extent, size=2000, crs=3765, context=context)
    assert result.srid == 3765


def test_graticule(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(-0.4 0.2, 0.3 0.4)", srid=4326)
    result = tools.graticule(layer, interval=0.5, context=context)
    columns = f"direction, degrees, label, {BOX}"
    assert read_rows(workspace, result, columns) == approx(
        [
            ("meridian", -0.5, "0.5°W", -0.5, 0, -0.5, 0.5),
            ("meridian", 0, "0°", 0, 0, 0, 0.5),
            ("meridian", 0.5, "0.5°E", 0.5, 0, 0.5, 0.5),
            ("parallel", 0, "0°", -0.5, 0, 0.5, 0),
            ("parallel", 0.5, "0.5°N", -0.5, 0.5, 0.5, 0.5),
        ]
    )


def test_map_tiles(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(16 45)", "POINT(-10 -10)", srid=4326)
    result = tools.map_tile_grid(layer, zoom=1, context=context)
    assert result.srid == 3857
    assert read_rows(workspace, result, "z, x, y, tile") == [
        (1, 0, 0, "1/0/0"),
        (1, 1, 0, "1/1/0"),
        (1, 0, 1, "1/0/1"),
        (1, 1, 1, "1/1/1"),
    ]
    result = tools.map_tile_grid(layer, zoom=1, only_at_features=True, context=context)
    assert read_rows(workspace, result, "tile") == [("1/1/0",), ("1/0/1",)]


def test_wrong_settings(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(SQUARE)
    with pytest.raises(ToolError, match="layer or an extent"):
        tools.square_grid(size=5, context=context)
    with pytest.raises(ToolError, match="at most 1,000,000 are possible"):
        tools.square_grid(layer, size=0.05, context=context)
    with pytest.raises(ToolError, match="at most 1,000,000 are possible"):
        tools.hexagon_grid(layer, side=0.05, context=context)
    with pytest.raises(ToolError, match="too small"):
        tools.point_grid(layer, width=500, height=5, context=context)
    with pytest.raises(ToolError, match="Choose a layer"):
        tools.square_grid(
            extent=(0, 0, 9, 9), size=5, only_at_features=True, context=context
        )


def test_too_much_detail_is_refused_at_once(
    make_vector: MakeVector, context: RunContext
) -> None:
    world = make_vector("LINESTRING(-179 -80, 179 80)", srid=4326)
    with pytest.raises(ToolError, match="too detailed"):
        tools.graticule(world, interval=0.01, context=context)
    square = make_vector("POLYGON((0 0, 90 0, 90 90, 0 90, 0 0))")
    with pytest.raises(ToolError, match="too small"):
        tools.regular_points(square, spacing=10, inset=1e308, context=context)
