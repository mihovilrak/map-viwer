"""Integration: polygons divided into parts, and shapes swept along others."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_partitions import (
    cut_ring,
    equal_cells,
    is_convex,
    is_monotone,
)
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]

RING = (
    "ARRAY(SELECT ARRAY[ST_X(p.geom), ST_Y(p.geom)] FROM"
    " ST_DumpPoints(ST_ExteriorRing(ST_GeometryN(geom, 1))) AS p ORDER BY p.path)"
)
L_SHAPE = "POLYGON((0 0,20 0,20 10,10 10,10 20,0 20,0 0))"
FRAME = "POLYGON((0 0,30 0,30 30,0 30,0 0),(10 10,20 10,20 20,10 20,10 10))"
COMB = (
    "POLYGON((0 0,70 0,70 30,60 30,60 10,50 10,50 30,40 30,40 10,30 10,30 30,20 30,"
    "20 10,10 10,10 30,0 30,0 0))"
)


def star(seed: int, corners: int = 24) -> str:
    """Return a polygon with corners at random distances from its middle."""
    rng = random.Random(seed)  # noqa: S311
    ring = [
        (r * math.cos(t), r * math.sin(t))
        for t in (math.tau * i / corners for i in range(corners))
        for r in [rng.uniform(20, 100)]
    ]
    return "POLYGON((" + ",".join(f"{x!r} {y!r}" for x, y in [*ring, ring[0]]) + "))"


def turns(ring: np.ndarray) -> np.ndarray:
    """Return the sine of the turn at every corner of a closed ring."""
    steps = np.diff(ring, axis=0)
    steps /= np.hypot(*steps.T)[:, None]
    after = np.roll(steps, -1, axis=0)
    return steps[:, 0] * after[:, 1] - steps[:, 1] * after[:, 0]


def bends_inwards(text: str) -> int:
    """Count the corners of a polygon without holes that bend inwards."""
    pairs = text.removeprefix("POLYGON((").removesuffix("))").split(",")
    ring = np.array([[float(v) for v in pair.split()] for pair in pairs])
    area = np.cross(
        np.c_[ring[:-1], ring[:-1, :1] * 0], np.c_[ring[1:], ring[1:, :1] * 0]
    )
    return int((turns(ring) * np.sign(area[:, 2].sum()) < 0).sum())


def covers_exactly(workspace: Workspace, parts: Vector, layer: Vector) -> bool:
    """Whether parts have no overlap, no gap and the same outline as their polygons."""
    query = sql.SQL(
        "SELECT o.area, sum(ST_Area(p.geom)), ST_Area(ST_SymDifference("
        "ST_Union(p.geom), o.geom)) FROM {} AS p,"
        " (SELECT ST_Union(geom) AS geom, sum(ST_Area(geom)) AS area FROM {}) AS o"
        " GROUP BY o.geom, o.area"
    ).format(workspace.relation(parts), workspace.relation(layer))
    with workspace.connection() as conn:
        row = conn.execute(query).fetchone()
    assert row is not None
    return row == pytest.approx((row[0], row[0], 0), rel=1e-9, abs=1e-6)


# --- parts of a special shape


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "least", "most"),
    [
        ("POLYGON((0 0,9 0,9 9,0 9,0 0))", 1, 1),
        ("POLYGON((0 0,4 0,9 0,9 9,0 9,0 0))", 1, 1),  # a vertex on a side
        (L_SHAPE, 2, 2),
        (FRAME, 4, 4),
        (COMB, 4, 7),
        *((star(seed), 2, 25) for seed in range(6)),
    ],
)
def test_convex_partition(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    least: int,
    most: int,
) -> None:
    layer = make_vector(shape)
    result = tools.convex_partition(layer, context=context)
    rows = read_rows(workspace, result, f"name, part, piece, {RING}")
    assert [row[:3] for row in rows] == [("f1", 1, i + 1) for i in range(len(rows))]
    assert least <= len(rows) <= most
    for *_, ring in rows:
        corners = turns(np.array(ring))
        assert (corners >= -1e-9).all() or (corners <= 1e-9).all()
    assert covers_exactly(workspace, result, layer)


@pytest.mark.integration
@pytest.mark.parametrize("seed", range(4))
def test_convex_parts_are_few(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, seed: int
) -> None:
    """Hertel and Mehlhorn: at most two cuts are left for each inward corner."""
    shape = star(seed, corners=40)
    result = tools.convex_partition(make_vector(shape), context=context)
    count = len(read_rows(workspace, result, "fid"))
    inward = bends_inwards(shape)
    assert math.ceil(inward / 2) + 1 <= count <= 2 * inward + 1


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "direction", "count"),
    [
        (L_SHAPE, "south to north", 1),
        # Teeth that point north: one part has the back with one tooth.
        (COMB, "south to north", 4),
        (COMB, "west to east", 1),
        (FRAME, "south to north", 2),
        ("POLYGON((0 0,9 0,9 9,0 9,0 0))", "west to east", 1),
        *(
            (star(seed), direction, None)
            for seed in range(4)
            for direction in ("south to north", "west to east")
        ),
    ],
)
def test_monotone_partition(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    direction: str,
    count: int | None,
) -> None:
    layer = make_vector(shape)
    result = tools.monotone_partition(layer, direction=direction, context=context)
    rings = [np.array(r) for (r,) in read_rows(workspace, result, RING)]
    if count is not None:
        assert len(rings) == count
    axis = 1 if direction == "south to north" else 0
    for ring in rings:
        # Independent: lines across the direction cut the outline at most twice.
        heights = np.unique(ring[:, axis])
        for height in (heights[:-1] + heights[1:]) / 2:
            above = ring[:, axis] > height
            assert (above[:-1] != above[1:]).sum() == 2
    assert covers_exactly(workspace, result, layer)


@pytest.mark.integration
@pytest.mark.parametrize("tool", ["convex_partition", "monotone_partition"])
def test_parts_of_several_features(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tool: str
) -> None:
    """Parts are numbered by polygon; what crosses itself is repaired first."""
    layer = make_vector(
        "MULTIPOLYGON(((0 0,9 0,9 9,0 0)),((50 0,59 0,59 9,50 0)))",
        "POLYGON((0 100,10 110,10 100,0 110,0 100))",
        "GEOMETRYCOLLECTION(POINT(0 0),POLYGON((0 200,9 200,9 209,0 200)))",
        "LINESTRING(0 0,5 5)",
    )
    result = tools[tool](layer, context=context)
    assert read_rows(workspace, result, "name, part, piece, ST_Area(geom)") == approx(
        [
            *(("f1", 1, 1, 40.5), ("f1", 2, 1, 40.5)),
            *(("f2", 1, 1, 25), ("f2", 2, 1, 25)),
            ("f3", 1, 1, 40.5),
        ]
    )


def test_shape_of_a_loop() -> None:
    points = np.array([[0, 0], [10, 0], [10, 10], [5, 2], [0, 10], [5, 0]], float)
    assert is_convex(points, (0, 1, 2, 4))
    assert is_convex(points, (0, 5, 1, 2))
    assert not is_convex(points, (0, 1, 2, 3, 4))
    assert not is_monotone(points, (0, 1, 2, 3, 4))
    assert is_monotone(points, (0, 1, 2, 3, 4), axis=0)


# --- equal areas


@pytest.mark.integration
@pytest.mark.parametrize("parts", [1, 2, 3, 7, 30])
@pytest.mark.parametrize("shape", [L_SHAPE, FRAME, COMB, star(11)])
def test_equal_areas(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    parts: int,
) -> None:
    layer = make_vector(shape)
    result = tools.split_into_equal_areas(layer, parts=parts, context=context)
    rows = read_rows(workspace, result, "name, piece, area, ST_Area(geom)")
    [(whole,)] = read_rows(workspace, layer, "ST_Area(geom)")
    share = whole / parts
    assert rows == approx([("f1", i + 1, share, share) for i in range(parts)])
    assert covers_exactly(workspace, result, layer)


@pytest.mark.integration
def test_equal_areas_are_compact(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A strip is cut across, so that four squares come out of it."""
    result = tools.split_into_equal_areas(
        make_vector("POLYGON((0 0,40 0,40 10,0 10,0 0))"), context=context
    )
    assert read_rows(workspace, result, "ST_XMin(geom), ST_XMax(geom)") == approx(
        [(0, 10), (10, 20), (20, 30), (30, 40)]
    )
    assert read_rows(workspace, result, "ST_Perimeter(geom)") == approx([(40,)] * 4)


@pytest.mark.integration
def test_size_of_the_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The number of parts is chosen for each feature by its size."""
    layer = make_vector(
        "POLYGON((0 0,100 0,100 10,0 10,0 0))",  # 1000: 3 times 333 or 4 times 250
        "POLYGON((0 0,10 0,10 10,0 10,0 0))",  # smaller than a part
        "MULTIPOLYGON(((0 0,30 0,30 10,0 10,0 0)),((50 0,80 0,80 10,50 10,50 0)))",
    )
    result = tools.split_into_equal_areas(layer, area=300, context=context)
    rows = read_rows(workspace, result, "name, area")
    assert rows == approx([("f1", 1000 / 3)] * 3 + [("f2", 100)] + [("f3", 300)] * 2)


@pytest.mark.integration
@pytest.mark.parametrize("srid", [4326, 3857])
def test_equal_areas_on_the_ground(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    flat = make_vector(
        "POLYGON((500000 5000000,501000 5000000,501000 5000500,500000 5000500,"
        "500000 5000000))"
    )
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    result = tools.split_into_equal_areas(layer, parts=5, context=context)
    globe = "ST_Area(ST_Transform(geom, 4326)::geography), area"
    for row in read_rows(workspace, result, globe):
        assert row == pytest.approx((100_000, 100_000), rel=2e-3)


def test_cut_ring() -> None:
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    east = np.array([1.0, 0])
    assert cut_ring(square, east, 4).tolist() == [[0, 0], [4, 0], [4, 10], [0, 10]]
    assert cut_ring(square, east, 20).tolist() == square.tolist()
    assert cut_ring(square, east, -1).tolist() == []
    assert cut_ring(np.empty((0, 2)), east, 1).tolist() == []


def test_equal_cells_of_a_square_with_a_hole() -> None:
    outer = np.array([[0, 0], [30, 0], [30, 10], [0, 10]], float)
    hole = np.array([[1, 1], [1, 9], [9, 9], [9, 1]], float)
    one, two = equal_cells([outer, hole], 2)
    # 300 - 64 = 236, so 118 on each side: x * 10 - 64 = 118
    assert one[:, 0].max() == pytest.approx(18.2)
    assert two[:, 0].min() == pytest.approx(18.2)


# --- sweeping

SHAPE = "POLYGON((1000 1000,1002 1000,1002 1006,1000 1006,1000 1000))"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "settings", "expected"),
    [
        # A rectangle of 2 by 6 m around its middle, or from its corner.
        ("POINT(50 50)", {}, "POLYGON((49 47,51 47,51 53,49 53,49 47))"),
        (
            "POINT(50 50)",
            {"origin": "south-west corner"},
            "POLYGON((50 50,52 50,52 56,50 56,50 50))",
        ),
        ("LINESTRING(0 0,10 0)", {}, "POLYGON((-1 -3,11 -3,11 3,-1 3,-1 -3))"),
        (
            "LINESTRING(0 0,10 10)",
            {},
            "POLYGON((-1 -3,1 -3,11 7,11 13,9 13,-1 3,-1 -3))",
        ),
        # The hole shrinks by 2 and 6 m, and a narrow one is closed.
        (
            "POLYGON((0 0,30 0,30 30,0 30,0 0),(10 10,20 10,20 20,10 20,10 10),"
            "(2 2,5 2,5 7,2 7,2 2))",
            {},
            "POLYGON((-1 -3,31 -3,31 33,-1 33,-1 -3),(11 13,19 13,19 17,11 17,11 13))",
        ),
        (
            "MULTIPOINT((0 0),(100 0))",
            {},
            "MULTIPOLYGON(((-1 -3,1 -3,1 3,-1 3,-1 -3)),((99 -3,101 -3,101 3,99 3,"
            "99 -3)))",
        ),
    ],
)
def test_minkowski_sum(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    shape: str,
    settings: dict[str, Any],
    expected: str,
) -> None:
    result = tools.minkowski_sum(
        make_vector(shape), make_vector(SHAPE), context=context, **settings
    )
    same = f"ST_Equals(geom, ST_GeomFromText('{expected}', 3765))"
    [row] = read_rows(workspace, result, f"fid, name, {same}, ST_AsText(geom)")
    assert row[:3] == (1, "f1", True), row[3]


@pytest.mark.integration
def test_minkowski_sum_of_curved_shapes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A place is covered if the turned shape around it touches the feature."""
    feature, shape = star(3, corners=9), L_SHAPE
    result = tools.minkowski_sum(
        make_vector(feature), make_vector(shape), context=context
    )
    query = sql.SQL(
        "SELECT ST_Intersects(t.geom, p.geom), ST_Intersects({}::geometry,"
        " ST_Translate(ST_Scale(ST_Translate({}::geometry, -10, -10),"
        " -1, -1), ST_X(p.geom), ST_Y(p.geom)))"
        " FROM {} AS t, (SELECT ST_SetSRID(ST_MakePoint(x + 0.3, y + 0.7), 3765)"
        " AS geom FROM generate_series(-120, 120, 6) AS x,"
        " generate_series(-120, 120, 6) AS y) AS p"
    ).format(
        sql.Literal(f"SRID=3765;{feature}"),
        sql.Literal(f"SRID=3765;{shape}"),
        workspace.relation(result),
    )
    with workspace.connection() as conn:
        rows = conn.execute(query).fetchall()
    assert len(rows) == 41**2
    assert {True, False} == {row[0] for row in rows}
    assert all(found == wanted for found, wanted in rows)


@pytest.mark.integration
def test_minkowski_sum_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The shape keeps its size, also if both layers have other systems."""
    layer = make_vector("POINT(16 45)", srid=4326)
    result = tools.minkowski_sum(layer, make_vector(SHAPE), context=context)
    [(area,)] = read_rows(workspace, result, "ST_Area(geom::geography)")
    assert area == pytest.approx(12, rel=1e-3)


@pytest.mark.integration
def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    dot, square = make_vector("POINT(0 0)"), make_vector("POLYGON((0 0,9 0,9 9,0 0))")
    for tool in ("convex_partition", "monotone_partition", "split_into_equal_areas"):
        with pytest.raises(ToolError, match="expected polygons"):
            tools[tool](dot, context=context)
    with pytest.raises(ToolError, match="at most"):
        tools.split_into_equal_areas(square, area=0.00001, context=context)
    with pytest.raises(ToolError, match="at least 1"):
        tools.split_into_equal_areas(square, parts=0, context=context)
    circle = tools.buffer(dot, distance=5, segments=100, context=context)
    line = make_vector(
        "LINESTRING(" + ",".join(f"{i} {i % 2}" for i in range(8000)) + ")"
    )
    with pytest.raises(ToolError, match="too many vertices"):
        tools.minkowski_sum(line, circle, context=context)
