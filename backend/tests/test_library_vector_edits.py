"""Integration: tools that simplify, smooth and move features."""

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
RIDGE = "LINESTRING(0 0, 50 1, 100 0)"
POINTS = "ST_NPoints(geom)"
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "simplify_douglas_peucker",
            [RIDGE],
            {"tolerance": 2},
            f"fid, name, {POINTS}",
            [(1, "f1", 2)],
        ),
        ("simplify_douglas_peucker", [RIDGE], {"tolerance": 0.5}, POINTS, [(3,)]),
        # the triangle has 50 square metres
        ("simplify_visvalingam_whyatt", [RIDGE], {"area": 60}, POINTS, [(2,)]),
        ("simplify_visvalingam_whyatt", [RIDGE], {"area": 40}, POINTS, [(3,)]),
        ("fast_simplify", [RIDGE], {"tolerance": 2}, POINTS, [(2,)]),
        (
            "smooth_chaikin",
            ["POLYGON((0 0, 8 8, 0 16, 0 0))"],
            {"iterations": 1},
            f"fid, {BOX}, {POINTS}",
            [(1, 0, 2, 6, 14, 7)],
        ),
        (
            "smooth_catmull_rom",
            ["LINESTRING(0 0, 5 0, 10 0, 15 0)"],
            {},
            f"{BOX}, {POINTS}",
            [(0, 0, 15, 0, 16)],
        ),
        (
            "densify_by_interval",
            ["LINESTRING(0 0, 100 0)"],
            {"interval": 30},
            f"{POINTS}, ST_Length(geom)",
            [(5, 100)],
        ),
        (
            "snap_points_to_grid",
            ["POINT(12 17)", "MULTIPOINT((1 1), (26 24))"],
            {"size": 10},
            f"fid, ST_NumGeometries(geom), {XY}",
            [(1, 1, 10, 20), (2, 2, 0, 0)],
        ),
        ("reduce_precision", ["POINT(1.26 2.34)"], {"size": 0.5}, XY, [(1.5, 2.5)]),
        (
            "remove_duplicate_vertices",
            ["LINESTRING(0 0, 0 0, 10 0, 10.5 0, 20 0)"],
            {},
            POINTS,
            [(4,)],
        ),
        (
            "remove_duplicate_vertices",
            ["LINESTRING(0 0, 0 0, 10 0, 10.5 0, 20 0)"],
            {"tolerance": 1},
            POINTS,
            [(3,)],
        ),
        (
            "remove_small_parts",
            [
                "MULTIPOLYGON(((0 0,9 0,9 9,0 9,0 0)),((20 0,22 0,22 9,20 9,20 0)))",
                "LINESTRING(0 0, 1 1)",
            ],
            {"width": 5, "height": 5},
            "fid, ST_NumGeometries(geom), ST_Area(geom)",
            [(1, 1, 81)],
        ),
        (
            "translate",
            ["MULTIPOINT Z ((1 2 3))"],
            {"east": 10, "north": -5, "up": 4},
            "ST_XMin(geom), ST_YMin(geom), ST_ZMax(geom)",
            [(11, -3, 7)],
        ),
        (
            "rotate",
            ["POINT(10 0)"],
            {"angle": 90, "around": "point", "x": 0, "y": 0},
            f"fid, {XY}",
            [(1, 0, -10)],
        ),
        ("rotate", ["LINESTRING(0 0, 20 0)"], {"angle": 90}, BOX, [(10, -10, 10, 10)]),
        (
            "rotate",
            ["POINT(0 0)", "POINT(20 0)"],
            {"angle": 90, "around": "centre of the layer"},
            XY,
            [(10, 10), (10, -10)],
        ),
        ("scale", [SQUARE], {}, BOX, [(-50, -50, 150, 150)]),
        (
            "scale",
            [SQUARE],
            {"x_factor": 0.5, "y_factor": -1, "around": "point", "x": 0, "y": 0},
            BOX,
            [(0, -100, 50, 0)],
        ),
        (
            "affine_transform",
            ["POINT(2 3)"],
            {"a": 2, "b": 1, "c": 100, "d": 5, "e": 10, "f": 200},
            XY,
            [(107, 240)],
        ),
        ("swap_x_and_y", ["POINT(2 3)"], {}, f"fid, {XY}", [(1, 3, 2)]),
        (
            "reverse_line_direction",
            ["LINESTRING(0 0, 5 0, 9 9)"],
            {},
            "fid, ST_X(ST_StartPoint(ST_GeometryN(geom, 1)))",
            [(1, 9)],
        ),
        (
            "project_points",
            ["POINT(0 0)", "POINT(10 0)"],
            {"bearing": 90, "distance_field": "value"},
            XY,
            [(1, 0), (12, 0)],
        ),
        (
            "array_of_translated_features",
            ["POINT(0 0)"],
            {"copies": 2, "east": 10},
            f'name, "copy", {XY}',
            [("f1", 0, 0, 0), ("f1", 1, 10, 0), ("f1", 2, 20, 0)],
        ),
        (
            "offset_lines",
            ["LINESTRING(0 0, 100 0)"],
            {"distance": 10},
            f"fid, {BOX}",
            [(1, 0, 10, 100, 10)],
        ),
        (
            "offset_lines",
            ["MULTILINESTRING((0 0, 100 0), (0 50, 100 50))"],
            {"distance": 10, "side": "right"},
            f"fid, {BOX}, ST_NumGeometries(geom)",
            [(1, 0, -10, 100, 40, 2)],
        ),
        (
            "array_of_offset_lines",
            ["LINESTRING(0 0, 100 0)"],
            {"count": 2, "spacing": 5},
            'name, "offset", ST_YMin(geom), ST_YMax(geom)',
            [
                ("f1", -10, -10, -10),
                ("f1", -5, -5, -5),
                ("f1", 5, 5, 5),
                ("f1", 10, 10, 10),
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


@pytest.mark.parametrize(
    ("tool", "settings", "bearing"),
    [
        ("translate", {"east": 1000}, None),
        ("project_points", {"distance": 1000, "bearing": 60}, 60),
    ],
)
def test_moves_are_in_metres(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    bearing: float | None,
) -> None:
    result = tools[tool](
        make_vector("POINT(16 45)", srid=4326), context=context, **settings
    )
    start = "ST_SetSRID(ST_MakePoint(16, 45), 4326)::geography"
    [(distance, angle)] = read_rows(
        workspace,
        result,
        f"ST_Distance({start}, geom::geography),"
        f" degrees(ST_Azimuth({start}, ST_GeometryN(geom, 1)::geography))",
    )
    assert distance == pytest.approx(1000, rel=1e-3)
    if bearing is not None:
        assert angle == pytest.approx(bearing, abs=0.01)


def test_wrong_settings(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("POINT(0 0)")
    with pytest.raises(ToolError, match="x and y"):
        tools.rotate(layer, angle=5, around="point", context=context)
    with pytest.raises(ToolError, match="flat"):
        tools.affine_transform(layer, a=0, context=context)
    with pytest.raises(ToolError, match="must not be 0"):
        tools.scale(layer, x_factor=0, context=context)
    with pytest.raises(ToolError, match="Enter a step"):
        tools.array_of_translated_features(layer, context=context)
