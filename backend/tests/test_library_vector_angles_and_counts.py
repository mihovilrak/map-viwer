"""Integration: parts, holes, slopes, angles and other details of shapes."""

from __future__ import annotations

import math
import random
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

HOLED = "(0 0,0 9,9 9,9 0,0 0),(1 1,2 1,2 2,1 1),(5 5,6 5,6 6,5 5)"


@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "part_count",
            [
                "POINT(1 1)",
                "MULTIPOINT((1 1),(2 2),(2 2))",
                "MULTILINESTRING((0 0,1 1),EMPTY,(5 5,6 6))",
                "GEOMETRYCOLLECTION(POINT(0 0),MULTIPOINT((1 1),(2 2)))",
            ],
            {},
            "fid, name, parts",
            [(1, "f1", 1), (2, "f2", 3), (3, "f3", 2), (4, "f4", 3)],
        ),
        (
            "hole_count",
            [
                f"POLYGON({HOLED})",
                f"MULTIPOLYGON(({HOLED}),((20 0,29 0,29 9,20 0)),"
                "((40 0,49 0,49 9,40 0),(45 1,46 1,46 2,45 1)))",
                "POLYGON((0 0,9 0,9 9,0 0))",
                "GEOMETRYCOLLECTION(POINT(0 0),POLYGON((0 0,9 0,9 9,0 0)))",
                "POINT(0 0)",
            ],
            {},
            "holes",
            [(2,), (3,), (0,), (0,), (0,)],
        ),
        # Two squares with a neck of 0.5 m between them; two points 3 and 4 m apart.
        (
            "minimum_clearance",
            [
                "POLYGON((0 0,10 0,10 4,20 4,20 0,30 0,30 10,20 10,20 4.5,10 4.5,"
                "10 10,0 10,0 0))",
                "MULTIPOINT((0 0),(3 4),(100 100))",
                "LINESTRING(0 0,100 0,100 7)",
                "POINT(5 5)",
            ],
            {},
            "clearance",
            [(0.5,), (5,), (7,), (None,)],
        ),
        # Sides of 3 m that rise by 4 m, and flat ones; the hole counts too.
        (
            "3d_perimeter",
            [
                "POLYGON Z ((0 0 0,3 0 4,3 3 4,0 3 0,0 0 0))",
                "POLYGON Z ((0 0 0,30 0 0,30 30 0,0 30 0,0 0 0),"
                "(5 5 0,8 5 4,8 8 4,5 8 0,5 5 0))",
            ],
            {},
            "perimeter_3d",
            [(5 + 3 + 5 + 3,), (120 + 16,)],
        ),
        (
            "3d_slope_of_lines",
            [
                "LINESTRING Z (0 0 10, 500 0 900, 100 0 20)",
                "LINESTRING Z (0 0 10, 3 4 5)",
                "MULTILINESTRING Z ((0 0 10, 10 0 90),(20 0 50, 50 0 60))",
                "LINESTRING Z (0 0 0, 5 5 9, 0 0 0)",
                "LINESTRING Z (0 0 0, 0 0 9)",
                "LINESTRING Z (0 0 7, 50 0 7)",
            ],
            {},
            "slope",
            [(10,), (-100,), (100,), (None,), (None,), (0,)],
        ),
        (
            "3d_slope_of_lines",
            ["LINESTRING Z (0 0 10, 3 4 5)", "LINESTRING Z (0 0 0, 1 0 1.7320508)"],
            {"unit": "degrees"},
            "slope",
            [(-45,), (60,)],
        ),
        # An L: five corners of 90 degrees and one that bends inwards.
        *(
            (
                "angle_at_vertices",
                [f"POLYGON(({ring}))"],
                {},
                "part, ring, vertex, round(angle::numeric, 6)::float, ST_AsText(geom)",
                expected,
            )
            for ring, expected in (
                (
                    "0 0,20 0,20 10,10 10,10 20,0 20,0 0",
                    [
                        (1, 1, 1, 90, "MULTIPOINT((0 0))"),
                        (1, 1, 2, 90, "MULTIPOINT((20 0))"),
                        (1, 1, 3, 90, "MULTIPOINT((20 10))"),
                        (1, 1, 4, 270, "MULTIPOINT((10 10))"),
                        (1, 1, 5, 90, "MULTIPOINT((10 20))"),
                        (1, 1, 6, 90, "MULTIPOINT((0 20))"),
                    ],
                ),
                (
                    "0 0,0 20,10 20,10 10,20 10,20 0,0 0",
                    [
                        (1, 1, 1, 90, "MULTIPOINT((0 0))"),
                        (1, 1, 2, 90, "MULTIPOINT((0 20))"),
                        (1, 1, 3, 90, "MULTIPOINT((10 20))"),
                        (1, 1, 4, 270, "MULTIPOINT((10 10))"),
                        (1, 1, 5, 90, "MULTIPOINT((20 10))"),
                        (1, 1, 6, 90, "MULTIPOINT((20 0))"),
                    ],
                ),
            )
        ),
        # In a hole the polygon is on the other side. Repeated vertices are skipped.
        (
            "angle_at_vertices",
            [
                "MULTIPOLYGON(((90 90,99 90,99 99,90 90)),((0 0,0 0,30 0,30 0,30 30,"
                "0 30,0 0,0 0),(10 10,20 10,20 20,10 10)))"
            ],
            {},
            "part, ring, vertex, round(angle::numeric, 6)::float",
            [
                *((1, 1, 1, 45), (1, 1, 2, 90), (1, 1, 3, 45)),
                *((2, 1, 1, 90), (2, 1, 3, 90), (2, 1, 5, 90), (2, 1, 6, 90)),
                *((2, 2, 1, 315), (2, 2, 2, 270), (2, 2, 3, 315)),
            ],
        ),
        # Lines: a right turn, straight on, a turn back; a closed line has no ends.
        (
            "angle_at_vertices",
            [
                "LINESTRING(0 0,10 0,10 -10,10 -20,10 -5)",
                "LINESTRING(0 0,10 0,10 10,0 0)",
                "LINESTRING(0 0,10 0)",
            ],
            {},
            "name, ring, vertex, round(angle::numeric, 6)::float",
            [
                *(("f1", None, 2, 90), ("f1", None, 3, 180), ("f1", None, 4, 0)),
                *(("f2", None, 1, 45), ("f2", None, 2, 90), ("f2", None, 3, 45)),
            ],
        ),
        # Lines without any length have no direction.
        (
            "angle_at_vertices",
            ["LINESTRING(1 1,1 1)", "LINESTRING(1 1,1 1,1 1)"],
            {},
            "angle",
            [],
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


def test_angles_of_a_polygon_add_up(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The angles of a polygon with n corners add up to (n - 2) * 180 degrees."""
    rng = random.Random(4)  # noqa: S311
    turns = sorted(rng.uniform(0, math.tau) for _ in range(15))
    ring = [
        (r * math.cos(t), r * math.sin(t))
        for t in turns
        for r in [rng.uniform(10, 100)]
    ]
    text = ",".join(f"{x!r} {y!r}" for x, y in [*ring, ring[0]])
    result = tools.angle_at_vertices(make_vector(f"POLYGON(({text}))"), context=context)
    angles = [row[0] for row in read_rows(workspace, result, "angle")]
    assert len(angles) == 15
    assert sum(angles) == pytest.approx(13 * 180)
    for i, angle in enumerate(angles):
        (ax, ay), (bx, by), (cx, cy) = ring[i - 1], ring[i], ring[(i + 1) % 15]
        inner = math.atan2(ay - by, ax - bx) - math.atan2(cy - by, cx - bx)
        assert angle == pytest.approx(math.degrees(inner) % 360)


SQUARE = "POLYGON Z ((500000 5000000 0,500100 5000000 0,500100 5000100 0,"
SQUARE += "500000 5000100 0,500000 5000000 0))"


@pytest.mark.parametrize(
    ("tool", "column", "expected"),
    [
        ("minimum_clearance", "clearance", 100),
        ("3d_perimeter", "perimeter_3d", 400),
        ("angle_at_vertices", "angle", 90),
    ],
)
@pytest.mark.parametrize("srid", [4326, 3857])
def test_measures_are_true_metres(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    column: str,
    expected: float,
    srid: int,
) -> None:
    flat = make_vector(SQUARE)
    layer = workspace.create_vector(
        sql.SQL("SELECT fid, ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    result = tools[tool](layer, context=context)
    for (value,) in read_rows(workspace, result, column):
        assert value == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ("tool", "shape", "message"),
    [
        ("hole_count", "POINT(1 1)", "not a polygon layer"),
        ("3d_perimeter", "LINESTRING Z (1 1 1,2 2 2)", "not a polygon layer"),
        ("3d_perimeter", "POLYGON((0 0,9 0,9 9,0 0))", "no Z values; use"),
        ("3d_slope_of_lines", "LINESTRING(0 0,5 5)", "no Z values; use"),
        ("3d_slope_of_lines", "POINT Z (0 0 1)", "not a line layer"),
        ("angle_at_vertices", "POINT(1 1)", "not a line or a polygon layer"),
    ],
)
def test_wrong_use(
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector(shape), context=context)
