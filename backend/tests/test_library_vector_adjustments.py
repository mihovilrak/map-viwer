"""Integration: right angles, curves through points, longitudes and coordinates."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_adjustments import catmull_rom, right_angles
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]

TEXT = "ST_AsText(geom)"
BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "bounding_diagonal",
            [
                "POLYGON((5 5,9 0,0 0,5 5))",
                "LINESTRING Z (0 9 5,3 4 1)",
                "POINT(1 1)",
                "LINESTRING(0 7,5 7)",
            ],
            {},
            f"fid, name, {TEXT}",
            [
                (1, "f1", "MULTILINESTRING((0 0,9 5))"),
                (2, "f2", "MULTILINESTRING((0 4,3 9))"),
                (4, "f4", "MULTILINESTRING((0 7,5 7))"),
            ],
        ),
        (
            "bounding_diagonal",
            ["LINESTRING Z (0 9 5,3 4 1)", "LINESTRING Z (1 1 0,1 1 5)"],
            {},
            TEXT,
            [
                ("MULTILINESTRING Z ((0 4 1,3 9 5))",),
                ("MULTILINESTRING Z ((1 1 0,1 1 5))",),
            ],
        ),
        (
            "densify_by_count",
            [
                "LINESTRING Z (0 0 0,10 0 20,10 4 0)",
                "MULTILINESTRING Z ((0 0 1,2 0 1),(5 5 1,5 7 3))",
            ],
            {},
            f"fid, name, {TEXT}",
            [
                (
                    *(1, "f1"),
                    "MULTILINESTRING Z ((0 0 0,5 0 10,10 0 20,10 2 10,10 4 0))",
                ),
                (
                    *(2, "f2"),
                    "MULTILINESTRING Z ((0 0 1,1 0 1,2 0 1),(5 5 1,5 6 2,5 7 3))",
                ),
            ],
        ),
        (
            "densify_by_count",
            ["POLYGON((0 0,0 9,9 0,0 0),(1 1,4 1,1 4,1 1))"],
            {"count": 2},
            TEXT,
            [
                (
                    "MULTIPOLYGON(((0 0,0 3,0 6,0 9,3 6,6 3,9 0,6 0,3 0,0 0),"
                    "(1 1,2 1,3 1,4 1,3 2,2 3,1 4,1 3,1 2,1 1)))",
                )
            ],
        ),
        (
            "wrap_around_x",
            ["POINT(5 1)", "POINT(-5 2)", "LINESTRING(-5 0,5 0)"],
            {"x": 0, "move": 100},
            TEXT,
            [
                ("POINT(5 1)",),
                ("POINT(95 2)",),
                ("MULTILINESTRING((95 0,100 0),(0 0,5 0))",),
            ],
        ),
        (
            "wrap_around_x",
            ["LINESTRING(-5 0,5 0)"],
            {"x": 2, "move": -20},
            f"ST_NumGeometries(geom), {BOX}, ST_Length(geom)",
            [(2, -18, 0, 2, 0, 10)],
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


@pytest.mark.integration
@pytest.mark.parametrize(("digits", "most"), [(2, 0.005), (0, 0.5), (-1, 5), (9, 1e-9)])
def test_quantize_coordinates(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    digits: int,
    most: float,
) -> None:
    """The coordinates move by at most half of the last digit and lose their tail."""
    rng = np.random.default_rng(1)
    places = rng.uniform(1000, 9000, (50, 2))
    layer = make_vector(*(f"POINT({x!r} {y!r})" for x, y in places.tolist()))
    result = tools.quantize_coordinates(layer, digits=digits, context=context)
    columns = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
    new = np.array(read_rows(workspace, result, columns))
    assert np.abs(new - places).max() <= most
    assert (new != places).any()
    if digits < 9:
        bits = new.view("u8")
        assert (bits % 2**20 == 0).all(), "the end of the numbers is not empty"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "kind"),
    [
        ("MULTIPOLYGON(((0 0,9 0,9 9,0 0)),((20 0,29 0,29 9,20 0)))", "MultiPolygon"),
        ("MULTILINESTRING Z ((0 0 5,9 0 5),(1 9 5,2 9 5))", "MultiLineString"),
        ("GEOMETRYCOLLECTION(POINT(0 0),LINESTRING(0 0,9 0))", "Geometry"),
    ],
)
def test_wrapped_layers_keep_their_type(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    kind: str,
) -> None:
    result = tools.wrap_around_x(make_vector(shape), x=5, move=-100, context=context)
    assert result.geom_type == kind
    size = "ST_Area(geom), ST_Length(geom), ST_IsValid(geom), ST_XMax(geom)"
    [row] = read_rows(workspace, result, size)
    [before] = read_rows(workspace, make_vector(shape), size)
    assert row[:3] == pytest.approx(before[:3])
    assert row[3] == 5


# --- longitudes


@pytest.mark.integration
@pytest.mark.parametrize(
    ("to", "shape", "expected"),
    [
        ("0 to 360", "POINT(-170 5)", "POINT(190 5)"),
        ("0 to 360", "POINT(170 5)", "POINT(170 5)"),
        ("0 to 360", "POINT(200 5)", "POINT(200 5)"),
        ("0 to 360", "MULTIPOINT((-170 5),(20 5))", "MULTIPOINT((190 5),(20 5))"),
        # it jumps over the date line, and becomes whole
        ("0 to 360", "LINESTRING(170 0,-170 0)", "LINESTRING(170 0,190 0)"),
        # it crosses Greenwich, and is cut
        (
            "0 to 360",
            "LINESTRING(-10 0,10 0)",
            "MULTILINESTRING((350 0,360 0),(0 0,10 0))",
        ),
        ("0 to 360", "LINESTRING(-10 0,0 0)", "LINESTRING(350 0,360 0)"),
        # parts on both sides of the date line become one
        (
            "0 to 360",
            "MULTIPOLYGON(((170 0,180 0,180 5,170 5,170 0)),"
            "((-180 0,-170 0,-170 5,-180 5,-180 0)))",
            "POLYGON((170 0,190 0,190 5,170 5,170 0))",
        ),
        (
            "0 to 360",
            "POLYGON((-180 -90,180 -90,180 90,-180 90,-180 -90))",
            "POLYGON((0 -90,360 -90,360 90,0 90,0 -90))",
        ),
        ("-180 to 180", "POINT(190 5)", "POINT(-170 5)"),
        ("-180 to 180", "POINT(-170 5)", "POINT(-170 5)"),
        (
            "-180 to 180",
            "LINESTRING(170 0,190 0)",
            "MULTILINESTRING((170 0,180 0),(-180 0,-170 0))",
        ),
        ("-180 to 180", "LINESTRING(350 0,10 0)", "LINESTRING(-10 0,10 0)"),
    ],
)
def test_shift_longitude(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    to: str,
    shape: str,
    expected: str,
) -> None:
    layer = make_vector(shape, srid=4326)
    result = tools.shift_longitude(layer, to=to, context=context)
    same = f"ST_Equals(geom, ST_GeomFromText('{expected}', 4326)), ST_IsValid(geom)"
    [row] = read_rows(workspace, result, f"{same}, {TEXT}")
    assert row[:2] == (True, True), row[2]


@pytest.mark.integration
@pytest.mark.parametrize("x", [-190, 370])
def test_shift_longitude_out_of_range(
    make_vector: MakeVector, context: RunContext, x: float
) -> None:
    with pytest.raises(ToolError, match="below -180 or above 360"):
        tools.shift_longitude(make_vector(f"POINT({x} 0)", srid=4326), context=context)


# --- points at the same place


@pytest.mark.integration
def test_points_displacement(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(50 50)", *["POINT(0 0)"] * 3)
    columns = f"name, overlapping, moved, {BOX.partition(', ST_XMax')[0]}"
    result = tools.points_displacement(layer, radius=5, context=context)
    assert read_rows(workspace, result, columns) == approx(
        [
            ("f1", 4, 5, 0, 5),
            ("f2", 1, 0, 50, 50),
            ("f3", 4, 5, 5, 0),
            ("f4", 4, 5, 0, -5),
            ("f5", 4, 5, -5, 0),
        ]
    )
    result = tools.points_displacement(
        make_vector("POINT(0 0)", "POINT(0 0)"),
        radius=2,
        first_angle=90,
        context=context,
    )
    assert read_rows(workspace, result, columns) == approx(
        [("f1", 2, 2, 2, 0), ("f2", 2, 2, -2, 0)]
    )


@pytest.mark.integration
def test_points_displacement_with_tolerance(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Points that are close to each other move to a circle around their middle."""
    layer = make_vector("POINT(0 0)", "POINT(3 0)", "POINT(6 0)", "POINT(10 0)")
    result = tools.points_displacement(layer, radius=1, tolerance=3, context=context)
    side = math.sqrt(3) / 2
    assert read_rows(
        workspace, result, "overlapping, moved, ST_XMin(geom), ST_YMin(geom)"
    ) == approx(
        [
            (3, math.hypot(3, 1), 3, 1),
            (3, math.hypot(side, 0.5), 3 + side, -0.5),
            (3, math.hypot(3 + side, 0.5), 3 - side, -0.5),
            (1, 0, 10, 0),
        ]
    )


@pytest.mark.integration
def test_points_displacement_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(16 45)", "POINT(16 45)", "POINT(17 45)", srid=4326)
    result = tools.points_displacement(layer, radius=100, context=context)
    rows = read_rows(
        workspace,
        result,
        "ST_Distance(geom::geography, 'SRID=4326;POINT(16 45)'::geography), moved",
    )
    assert rows[0] == pytest.approx((100, 100), rel=1e-3)
    assert rows[1] == pytest.approx((100, 100), rel=1e-3)
    assert rows[2][1] == 0


# --- curves


def test_catmull_rom_by_hand() -> None:
    """The middle of a span between evenly spaced points, by the usual weights."""
    path = np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]])
    curve = catmull_rom(path, 2)
    assert curve[::2].tolist() == path.tolist()
    # Equal distances make it the uniform spline: (-p0 + 9 p1 + 9 p2 - p3) / 16.
    assert curve[3] == pytest.approx(
        (-path[0] + 9 * path[1] + 9 * path[2] - path[3]) / 16
    )
    # At the end, the point before is mirrored.
    before = 2 * path[0] - path[1]
    assert curve[1] == pytest.approx(
        (-before + 9 * path[0] + 9 * path[1] - path[2]) / 16
    )


def test_catmull_rom_special_cases() -> None:
    two = np.array([[0, 0], [5, 5.0]])
    assert catmull_rom(two, 9).tolist() == two.tolist()
    repeated = np.array([[0, 0], [0, 0], [5, 5], [5, 5.0]])
    assert catmull_rom(repeated, 9).tolist() == two.tolist()
    # A closed curve is as smooth at its start as at its other corners.
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0.0]])
    curve = catmull_rom(square, 8)
    assert curve[0].tolist() == curve[-1].tolist() == [0, 0]
    away = np.hypot(*(curve - 5).T)
    assert away[:8] == pytest.approx(away[8:16])
    assert away[:8] == pytest.approx(away[24:32])


@pytest.mark.integration
def test_curve_through_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    corners = [(10, 10), (0, 0), (0, 10), (10, 0)]
    layer = make_vector(*(f"POINT({x} {y})" for x, y in corners), "POINT(90 90)")
    with_order = tools.field_calculator(
        layer,
        field_name="place",
        expression='case when "value" = 1 then 3 when "value" = 2 then 1'
        ' when "value" = 3 then 4 when "value" = 4 then 2 end',
        context=context,
    )
    chosen = tools.extract_by_expression(
        with_order, expression='"value" < 5', context=context
    )
    result = tools.curve_through_points(
        chosen, order_field="place", segments=2, context=context
    )
    points = "ARRAY(SELECT ARRAY[ST_X(p.geom), ST_Y(p.geom)]"
    points += " FROM ST_DumpPoints(geom) AS p ORDER BY p.path)"
    [(count, line)] = read_rows(workspace, result, f"points, {points}")
    path = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert count == 4
    assert np.array(line[::2]) == pytest.approx(np.array(path))
    assert line[3] == pytest.approx([11.25, 5])

    closed = tools.curve_through_points(
        chosen, order_field="place", segments=2, close=True, context=context
    )
    [(_, line)] = read_rows(workspace, closed, f"points, {points}")
    assert len(line) == 9
    assert line[1] == pytest.approx([5, -1.25])
    assert line[7] == pytest.approx([-1.25, 5])


@pytest.mark.integration
def test_curve_through_points_groups(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """One curve for each group; a group with one point has none."""
    layer = make_vector(*(f"POINT({i} {i * i})" for i in range(7)))
    grouped = tools.field_calculator(
        layer,
        field_name="grp",
        expression='case when "value" < 4 then 1 when "value" < 7 then 2 end',
        context=context,
    )
    result = tools.curve_through_points(grouped, group_field="grp", context=context)
    assert read_rows(workspace, result, "grp, points, ST_NPoints(geom)") == [
        (1, 3, 21),
        (2, 3, 21),
    ]


# --- right angles


def angles(ring: np.ndarray) -> np.ndarray:
    """Return the angle of every corner of a closed ring, from 0 to 180 degrees."""
    steps = ring[1:] - ring[:-1]
    steps = steps / np.hypot(*steps.T)[:, None]
    turns = (steps * np.roll(steps, -1, axis=0)).sum(axis=1)
    return 180 - np.degrees(np.arccos(np.clip(turns, -1, 1)))


def turned(points: Any, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(points, float) @ np.array(
        [[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]
    )


HOUSE = [[0, 0], [30, 0], [30, 20], [18, 20], [18, 12], [0, 12], [0, 0]]


@pytest.mark.parametrize("degrees", [0, 17, 45, 89.5, 200])
def test_right_angles(degrees: float) -> None:
    """A crooked house gets right angles; the result is the best least-squares fit."""
    rng = np.random.default_rng(int(degrees))
    ring = turned(HOUSE, degrees)
    ring[:-1] += rng.uniform(-0.6, 0.6, (6, 2))
    ring[-1] = ring[0]
    [result] = right_angles([ring.copy()], 15)
    assert angles(result) == pytest.approx(np.full(6, 90), abs=1e-6)
    assert result[0].tolist() == result[-1].tolist()

    # Independent: for the direction that was found, solve for one x for each wall
    # that runs up and one y for each wall across.
    step = result[1] - result[0]
    angle = math.degrees(math.atan2(step[1], step[0]))
    flat = turned(ring[:-1], -angle)
    x_of, y_of = [0, 1, 1, 2, 2, 0], [0, 0, 1, 1, 2, 2]
    matrix = np.zeros((12, 6))
    matrix[np.arange(6), x_of] = 1
    matrix[np.arange(6, 12), np.array(y_of) + 3] = 1
    best, *_ = np.linalg.lstsq(matrix, np.concatenate([flat[:, 0], flat[:, 1]]))
    fitted = np.stack([best[:3][x_of], best[3:][y_of]], axis=1)
    assert turned(result[:-1], -angle) == pytest.approx(fitted, abs=1e-6)


def test_right_angles_leaves_slanted_segments() -> None:
    """A segment off by more than the tolerance keeps its ends where walls end."""
    ring = np.array([[0, 0], [20, 0.5], [20, 10], [10, 20], [0, 20], [0, 0]], float)
    [result] = right_angles([ring], 5)
    assert angles(result) == pytest.approx([90, 135, 135, 90, 90], abs=2)
    assert angles(result)[[0, 3, 4]] == pytest.approx([90, 90, 90], abs=1e-6)
    [strict] = right_angles([ring], 0.5)
    assert angles(strict)[-1] == pytest.approx(angles(ring)[-1], abs=0.2)


def test_right_angles_of_holes_and_heights() -> None:
    """A hole follows the outer ring, and heights stay."""
    outer = np.column_stack([turned(HOUSE, 30), np.arange(7)])
    hole = np.array([[5, 3], [10, 3.3], [10.2, 8], [5, 8], [5, 3]])
    hole = np.column_stack([turned(hole, 30), np.full(5, 9)])
    new_outer, new_hole = right_angles([outer, hole], 15)
    assert new_outer == pytest.approx(outer)
    assert new_hole[:, 2].tolist() == [9] * 5
    along, wall = new_hole[1, :2] - new_hole[0, :2], outer[1, :2] - outer[0, :2]
    assert along[0] * wall[1] - along[1] * wall[0] == pytest.approx(0, abs=1e-9)


def test_right_angles_without_any_length() -> None:
    dot = np.zeros((3, 2))
    assert right_angles([dot], 15)[0].tolist() == dot.tolist()


@pytest.mark.integration
def test_orthogonalize(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "POLYGON((0 0,30 1,29 20,0 20,0 0))",
        "LINESTRING(0 0,50 0,52 40)",
        # the thin wedge would become flat
        "POLYGON((0 0,50 0,50 1,0 0))",
        "GEOMETRYCOLLECTION(POINT(7 7),LINESTRING(0 0,9 0,9 9))",
    )
    result = tools.orthogonalize(layer, tolerance=10, context=context)
    corner = (
        "degrees(ST_Angle(ST_PointN({0}, 1), ST_PointN({0}, 2), ST_PointN({0}, 3)))"
    )
    ring = "ST_ExteriorRing(ST_GeometryN(geom, 1))"
    line = "ST_GeometryN(geom, 1)"
    rows = read_rows(
        workspace,
        result,
        f"name, CASE fid WHEN 1 THEN {corner.format(ring)}"
        f" WHEN 2 THEN {corner.format(line)} END, ST_IsValid(geom), {TEXT}",
    )
    assert [row[0] for row in rows] == ["f1", "f2", "f3", "f4"]
    assert min(rows[0][1], 360 - rows[0][1]) == pytest.approx(90, abs=1e-5)
    assert min(rows[1][1], 360 - rows[1][1]) == pytest.approx(90, abs=1e-5)
    assert all(row[2] for row in rows)
    assert rows[2][3] == "POLYGON((0 0,50 0,50 1,0 0))"
    assert rows[3][3].startswith("GEOMETRYCOLLECTION(POINT(7 7)")
    assert any("1 features would become invalid" in e.message for e in context.entries)


@pytest.mark.integration
def test_orthogonalize_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Angles are right on the ground, not in degrees."""
    flat = make_vector(
        "POLYGON((500000 5000000,500030 5000001,500029 5000020,500000 5000020,"
        "500000 5000000))"
    )
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, 4326) AS geom FROM {}").format(
            workspace.relation(flat)
        ),
        srid=4326,
    )
    result = tools.orthogonalize(layer, context=context)
    points = "ARRAY(SELECT ARRAY[ST_X(p.geom), ST_Y(p.geom)]"
    points += " FROM ST_DumpPoints(ST_Transform(geom, 32633)) AS p ORDER BY p.path)"
    [(ring,)] = read_rows(workspace, result, points)
    assert angles(np.array(ring)) == pytest.approx(np.full(4, 90), abs=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "shape", "settings", "message"),
    [
        ("densify_by_count", "POINT(1 1)", {}, "not a line or a polygon layer"),
        ("densify_by_count", "LINESTRING(0 0,1 1)", {"count": 0}, "at least 1"),
        ("shift_longitude", "POINT(1 1)", {}, "not in degrees"),
        ("wrap_around_x", "POINT(1 1)", {"x": 0, "move": 0}, "must not be 0"),
        ("points_displacement", "LINESTRING(0 0,1 1)", {}, "not a point layer"),
        ("curve_through_points", "LINESTRING(0 0,1 1)", {}, "not a point layer"),
        ("orthogonalize", "POINT(1 1)", {}, "not a line or a polygon layer"),
        ("quantize_coordinates", "POINT(1 1)", {"digits": 16}, "at most 15"),
    ],
)
def test_wrong_use(
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector(shape), context=context, **settings)


@pytest.mark.integration
def test_too_many_vertices(make_vector: MakeVector, context: RunContext) -> None:
    line = ",".join(f"{i} 0" for i in range(200))
    layer = make_vector(f"LINESTRING({line})")
    with pytest.raises(ToolError, match="at most"):
        tools.densify_by_count(layer, count=10_000, context=context)


def test_groups_are_connected_vertices() -> None:
    """Walls that share corners become one, whatever their order."""
    pairs = list(itertools.pairwise(range(5)))
    ring = np.array([[i, 0.01 * (-1) ** i] for i in range(5)] + [[2, 9], [0, 0.01]])
    [result] = right_angles([ring], 15)
    assert len({round(y, 9) for _, y in result[: len(pairs)]}) == 1
